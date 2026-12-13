import http.server
import socketserver
import json
import threading
import time
import secrets
import hmac
import csv
import io
from urllib.parse import urlparse, parse_qs
from typing import Optional, Dict, Any, Callable


class DashboardServer:
    def __init__(self, port: int = 8000, host: str = '127.0.0.1'):
        if host != '127.0.0.1':
            raise ValueError('Kontrol paneli yalnızca 127.0.0.1 üzerinde açılabilir')
        self.port = port
        self.host = host
        self.server: Optional[socketserver.TCPServer] = None
        self.thread: Optional[threading.Thread] = None
        self.running = False

        # Security key generated at startup
        self.auth_key = secrets.token_urlsafe(32)

        # Callbacks to integrate with robot_core
        self.get_state_cb: Optional[Callable[[], Dict[str, Any]]] = None
        self.get_events_cb: Optional[Callable[[], list]] = None
        self.post_emergency_cb: Optional[Callable[[], None]] = None
        self.post_reset_cb: Optional[Callable[[], None]] = None
        self.post_mission_cb: Optional[Callable[[str], None]] = None

    def set_callbacks(self,
                      get_state: Optional[Callable[[], Dict[str, Any]]] = None,
                      get_events: Optional[Callable[[], list]] = None,
                      post_emergency: Optional[Callable[[], None]] = None,
                      post_reset: Optional[Callable[[], None]] = None,
                      post_mission: Optional[Callable[[str], None]] = None):
        self.get_state_cb = get_state
        self.get_events_cb = get_events
        self.post_emergency_cb = post_emergency
        self.post_reset_cb = post_reset
        self.post_mission_cb = post_mission

    def start(self):
        """Start the HTTP server in a background thread."""
        if self.running:
            return

        class RequestHandler(http.server.BaseHTTPRequestHandler):
            server_instance = self  # Reference to outer class

            def do_GET(self):
                if not self.valid_host():
                    self.send_error(403, 'Invalid Host header')
                    return
                parsed = urlparse(self.path)
                path = parsed.path

                if path == '/durum':
                    self.handle_durum()
                elif path == '/olaylar':
                    self.handle_olaylar()
                elif path == '/rapor.csv':
                    self.handle_rapor()
                elif path == '/':
                    self.handle_index()
                else:
                    self.send_error(404)

            def do_POST(self):
                if not self.valid_host():
                    self.send_error(403, 'Invalid Host header')
                    return
                parsed = urlparse(self.path)
                path = parsed.path

                try:
                    content_length = int(self.headers.get('Content-Length', '0'))
                except ValueError:
                    self.send_error(400, 'Invalid Content-Length')
                    return
                if content_length < 0 or content_length > 4096:
                    self.send_error(413, 'Request body too large')
                    return
                try:
                    body = self.rfile.read(content_length).decode('utf-8')
                except UnicodeDecodeError:
                    self.send_error(400, 'Invalid UTF-8 body')
                    return
                params = parse_qs(body) if body else {}

                if 'key' not in params or not hmac.compare_digest(params['key'][0], self.server_instance.auth_key):
                    self.send_error(401, 'Invalid auth key')
                    return

                if path == '/acil-durdur':
                    self.handle_acil_durdur()
                elif path == '/sifirla':
                    self.handle_sifirla()
                elif path == '/gorev':
                    self.handle_gorev(params)
                else:
                    self.send_error(404)

            def valid_host(self):
                expected = f"127.0.0.1:{self.server.server_address[1]}"
                return self.headers.get('Host', '') == expected

            def handle_durum(self):
                if self.server_instance.get_state_cb:
                    state = self.server_instance.get_state_cb()
                else:
                    state = {'error': 'No state callback'}
                self.send_json(state)

            def handle_olaylar(self):
                if self.server_instance.get_events_cb:
                    events = self.server_instance.get_events_cb()
                else:
                    events = []
                self.send_json(events)

            def handle_rapor(self):
                if self.server_instance.get_events_cb:
                    events = self.server_instance.get_events_cb()
                else:
                    events = []

                output = io.StringIO(newline='')
                writer = csv.writer(output)
                writer.writerow(['zaman', 'tur', 'seviye', 'puan', 'nesne', 'x', 'y', 'gerekce'])
                for e in events:
                    writer.writerow([e.get(k, '') for k in ('zaman', 'tur', 'seviye', 'puan', 'nesne', 'x', 'y', 'gerekce')])
                csv_data = output.getvalue()
                self.send_response(200)
                self.send_header('Content-Type', 'text/csv')
                self.send_header('Content-Disposition', 'attachment; filename="rapor.csv"')
                self.end_headers()
                self.wfile.write(csv_data.encode('utf-8'))

            def handle_index(self):
                html = self.server_instance.get_dashboard_html()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(html.encode('utf-8'))

            def handle_acil_durdur(self):
                if self.server_instance.post_emergency_cb:
                    self.server_instance.post_emergency_cb()
                self.send_json({'status': 'ok', 'message': 'Acil durdurma tetiklendi'})

            def handle_sifirla(self):
                if self.server_instance.post_reset_cb:
                    self.server_instance.post_reset_cb()
                self.send_json({'status': 'ok', 'message': 'Sıfırlama yapıldı'})

            def handle_gorev(self, params):
                action = params.get('action', [''])[0]
                if action in ('baslat', 'devam', 'iptal') and self.server_instance.post_mission_cb:
                    self.server_instance.post_mission_cb(action)
                    self.send_json({'status': 'ok', 'message': f'Görev: {action}'})
                else:
                    self.send_error(400, 'Geçersiz eylem')

            def send_json(self, data):
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.end_headers()
                self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))

            def log_message(self, format, *args):
                # Suppress default log messages
                pass

        class LocalTCPServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = LocalTCPServer((self.host, self.port), RequestHandler)
        self.port = self.server.server_address[1]
        self.running = True

        self.thread = threading.Thread(target=self._run_server, daemon=True)
        self.thread.start()

        print(f'Dashboard hazir: http://{self.host}:{self.port}')

    def _run_server(self):
        self.server.serve_forever(poll_interval=0.1)

    def stop(self):
        self.running = False
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self.thread:
            self.thread.join(timeout=1.0)

    def get_dashboard_html(self) -> str:
        return f'''<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Robot Core - Kontrol Paneli</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1000px; margin: 0 auto; }}
        .header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }}
        h1 {{ color: #333; }}
        .emergency-btn {{
            background: #ff0000; color: white; border: none; padding: 15px 30px;
            font-size: 18px; font-weight: bold; border-radius: 8px; cursor: pointer;
            transition: background 0.2s;
        }}
        .emergency-btn:hover {{ background: #cc0000; }}
        .emergency-btn:active {{ background: #990000; }}
        .panel {{ background: white; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .panel h2 {{ margin-top: 0; color: #444; }}
        .status-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; }}
        .status-item {{ background: #f8f9fa; padding: 15px; border-radius: 6px; }}
        .status-label {{ font-size: 12px; color: #666; text-transform: uppercase; }}
        .status-value {{ font-size: 24px; font-weight: bold; color: #333; }}
        .status-value.DUR {{ color: #ff0000; }}
        .status-value.YAVASLA {{ color: #ff8800; }}
        .status-value.DEVAM {{ color: #00aa00; }}
        .reason {{ background: #fff3cd; border: 1px solid #ffc107; padding: 15px; border-radius: 6px; margin-top: 10px; }}
        .map-canvas {{ width: 100%; height: 300px; background: #fafafa; border: 1px solid #ddd; border-radius: 6px; }}
        .controls {{ display: flex; gap: 10px; flex-wrap: wrap; }}
        .btn {{ padding: 10px 20px; border: none; border-radius: 6px; cursor: pointer; font-size: 14px; }}
        .btn-primary {{ background: #007bff; color: white; }}
        .btn-secondary {{ background: #6c757d; color: white; }}
        .btn-danger {{ background: #dc3545; color: white; }}
        .event-list {{ max-height: 300px; overflow-y: auto; }}
        .event-item {{ padding: 10px; border-bottom: 1px solid #eee; font-family: monospace; font-size: 13px; }}
        .event-item:last-child {{ border-bottom: none; }}
        .event-HATA {{ background: #f8d7da; }}
        .event-UYARI {{ background: #fff3cd; }}
        .event-BILGI {{ background: #d1ecf1; }}
        .key-display {{ background: #f8f9fa; padding: 10px; border-radius: 4px; font-family: monospace; font-size: 12px; margin-bottom: 10px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Robot Core - Kontrol Paneli</h1>
            <button class="emergency-btn" onclick="postAction('/acil-durdur')">🛑 ACİL DURDUR</button>
        </div>

        <div class="key-display">
            Auth Key: <code id="authKey">{self.auth_key}</code>
            <button class="btn btn-secondary" onclick="copyKey()">Kopyala</button>
        </div>

        <div class="panel">
            <h2>Durum</h2>
            <div class="status-grid">
                <div class="status-item">
                    <div class="status-label">Görev Durumu</div>
                    <div class="status-value" id="missionState">BEKLE</div>
                </div>
                <div class="status-item">
                    <div class="status-label">Hız</div>
                    <div class="status-value" id="speed">0.00 m/s</div>
                </div>
                <div class="status-item">
                    <div class="status-label">Risk Seviyesi</div>
                    <div class="status-value" id="riskLevel">DEVAM</div>
                </div>
                <div class="status-item">
                    <div class="status-label">Batarya</div>
                    <div class="status-value" id="battery">%100</div>
                </div>
                <div class="status-item">
                    <div class="status-label">Konum</div>
                    <div class="status-value" id="position">(0.00, 0.00)</div>
                </div>
                <div class="status-item">
                    <div class="status-label">Yön</div>
                    <div class="status-value" id="heading">0.0°</div>
                </div>
            </div>
            <div class="reason" id="reason">Gerekçe: -</div>
        </div>

        <div class="panel">
            <h2>Harita</h2>
            <canvas class="map-canvas" id="mapCanvas"></canvas>
        </div>

        <div class="panel">
            <h2>Görev Kontrolü</h2>
            <div class="controls">
                <button class="btn btn-primary" onclick="postAction('/gorev', 'baslat')">▶ Başlat</button>
                <button class="btn btn-primary" onclick="postAction('/gorev', 'devam')">⏯ Devam</button>
                <button class="btn btn-secondary" onclick="postAction('/gorev', 'iptal')">⏹ İptal</button>
                <button class="btn btn-danger" onclick="postAction('/sifirla')">🔄 Sıfırla</button>
                <button class="btn btn-secondary" onclick="downloadReport()">📥 Rapor İndir</button>
            </div>
        </div>

        <div class="panel">
            <h2>Olaylar</h2>
            <div class="event-list" id="eventList">Yükleniyor...</div>
        </div>
    </div>

    <script>
        const authKey = '{self.auth_key}';

        function copyKey() {{
            navigator.clipboard.writeText(authKey);
            alert('Auth key kopyalandı');
        }}

        async function fetchJSON(url) {{
            const res = await fetch(url);
            if (!res.ok) throw new Error(`HTTP ${{res.status}}`);
            return res.json();
        }}

        async function postAction(path, action) {{
            const params = new URLSearchParams();
            params.append('key', authKey);
            if (action) params.append('action', action);

            const res = await fetch(path, {{
                method: 'POST',
                headers: {{
                    'Content-Type': 'application/x-www-form-urlencoded',
                    'Host': '127.0.0.1'
                }},
                body: params.toString()
            }});

            if (!res.ok) {{
                const err = await res.json();
                alert('Hata: ' + (err.message || res.statusText));
            }} else {{
                const data = await res.json();
                console.log(data);
            }}
        }}

        async function downloadReport() {{
            const res = await fetch('/rapor.csv');
            if (!res.ok) return;
            const blob = await res.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'rapor.csv';
            a.click();
            URL.revokeObjectURL(url);
        }}

        function updateDashboard() {{
            fetchJSON('/durum').then(data => {{
                if (data.error) return;
                document.getElementById('missionState').textContent = data.mission_state || 'BEKLE';
                document.getElementById('speed').textContent = data.speed?.toFixed(2) + ' m/s' || '0.00 m/s';
                document.getElementById('riskLevel').textContent = data.risk_level || 'DEVAM';
                document.getElementById('riskLevel').className = 'status-value ' + (data.risk_level || 'DEVAM');
                document.getElementById('battery').textContent = '%' + (data.battery?.toFixed(0) || '100');
                document.getElementById('position').textContent = `(${{(data.x||0).toFixed(2)}}, {{(data.y||0).toFixed(2)}})`;
                document.getElementById('heading').textContent = (data.heading !== undefined ? (data.heading * 180 / Math.PI).toFixed(1) : '0.0') + '°';
                document.getElementById('reason').textContent = 'Gerekçe: ' + (data.reason || '-');
                drawMap(data);
            }}).catch(e => console.error('Durum hatası:', e));

            fetchJSON('/olaylar').then(events => {{
                const list = document.getElementById('eventList');
                if (!events || events.length === 0) {{
                    list.innerHTML = '<div class="event-item">Olay yok</div>';
                    return;
                }}
                list.innerHTML = events.slice(-50).reverse().map(e => `
                    <div class="event-item event-${{e.tur || 'BILGI'}}">
                        [${{e.zaman?.toFixed(1) || '?'}}s] ${{e.tur}}: ${{e.gerekce || e.nesne || ''}} (puan: ${{e.puan || 0}}, ${{e.x?.toFixed(2) || '?'}}, ${{e.y?.toFixed(2) || '?'}})
                    </div>
                `).join('');
            }}).catch(e => console.error('Olay hatası:', e));
        }}

        function drawMap(data) {{
            const canvas = document.getElementById('mapCanvas');
            const ctx = canvas.getContext('2d');
            const w = canvas.width = canvas.clientWidth;
            const h = canvas.height = canvas.clientHeight;

            ctx.clearRect(0, 0, w, h);

            // Grid
            ctx.strokeStyle = '#eee';
            ctx.lineWidth = 1;
            const scale = Math.min(w, h) / 20; // 10m radius
            const cx = w / 2;
            const cy = h / 2;

            for (let i = -10; i <= 10; i++) {{
                const x = cx + i * scale;
                const y = cy + i * scale;
                ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
            }}

            // Axes
            ctx.strokeStyle = '#999';
            ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, h); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(w, cy); ctx.stroke();

            // Robot
            const rx = cx;
            const ry = cy;
            ctx.fillStyle = 'blue';
            ctx.beginPath();
            ctx.ellipse(rx, ry, 15, 10, -data.heading || 0, 0, Math.PI * 2);
            ctx.fill();

            // Heading
            ctx.strokeStyle = 'yellow';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.moveTo(rx, ry);
            ctx.lineTo(rx + 30 * Math.cos(-(data.heading || 0)), ry + 30 * Math.sin(-(data.heading || 0)));
            ctx.stroke();

            // Tracks
            if (data.tracks) {{
                for (const t of data.tracks) {{
                    const tx = cx + t.x * scale;
                    const ty = cy - t.y * scale;
                    ctx.fillStyle = t.color || 'black';
                    ctx.beginPath();
                    ctx.arc(tx, ty, 8, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.fillStyle = 'black';
                    ctx.font = '10px Arial';
                    ctx.fillText(`#${{t.id}}`, tx - 10, ty - 12);
                    ctx.fillText(t.sinif || '', tx - 15, ty + 20);
                }}
            }}
        }}

        // Update every 500ms (2 Hz)
        setInterval(updateDashboard, 500);
        updateDashboard();
    </script>
</body>
</html>'''


def run_dashboard_demo():
    """Demo function to test dashboard independently"""
    server = DashboardServer()

    # Mock callbacks
    state_data = {
        'mission_state': 'DEVRIYE',
        'speed': 0.5,
        'risk_level': 'DEVAM',
        'battery': 80,
        'x': 2.5,
        'y': 1.0,
        'heading': 0.5,
        'reason': 'Yol açık, hedefe ilerliyor',
        'tracks': [
            {'id': 1, 'x': 3, 'y': 1, 'sinif': 'insan', 'color': 'red'},
            {'id': 2, 'x': 5, 'y': 0, 'sinif': 'engel', 'color': 'gray'},
        ]
    }

    events_data = [
        {'zaman': 1.2, 'tur': 'BILGI', 'seviye': 0, 'puan': 10, 'nesne': 'engel', 'x': 5, 'y': 0, 'gerekce': 'Engel tespit edildi'},
        {'zaman': 3.5, 'tur': 'UYARI', 'seviye': 1, 'puan': 45, 'nesne': 'insan', 'x': 3, 'y': 1, 'gerekce': 'İnsan yaklaşıyor'},
    ]

    server.set_callbacks(
        get_state=lambda: state_data,
        get_events=lambda: events_data,
        post_emergency=lambda: print('ACIL DURDUR!'),
        post_reset=lambda: print('SIFIRLA!'),
        post_mission=lambda a: print(f'GOREV: {a}')
    )

    server.start()

    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print('\nKapatılıyor...')
    finally:
        server.stop()


if __name__ == '__main__':
    run_dashboard_demo()
