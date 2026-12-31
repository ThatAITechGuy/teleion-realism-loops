import http.server,sys,pathlib,functools
O=pathlib.Path(sys.argv[2])
class H(http.server.SimpleHTTPRequestHandler):
    def do_POST(s):
        b=s.rfile.read(int(s.headers['Content-Length']));(O/pathlib.Path(s.path).name).write_bytes(b);s.send_response(204);s.end_headers()
    def log_message(s,*a):pass
http.server.ThreadingHTTPServer(('127.0.0.1',int(sys.argv[1])),functools.partial(H,directory=sys.argv[3])).serve_forever()
