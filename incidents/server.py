"""The program every generated app runs. It only answers "ok" when everything it depends on really works."""
import http.server, json, os, signal, socket, ssl, struct, sys, time, urllib.error, urllib.request

env, NAME = os.environ, os.environ["APP_NAME"]
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {NAME}: {message}", flush=True)


def check_database():
    """Log in to Postgres with a plain password, using just the wire protocol."""
    user, host = env["DB_USER"], env["DB_HOST"]
    with socket.create_connection((host, int(env.get("DB_PORT", 5432))), 2) as s:
        body = struct.pack("!I", 196608) + b"".join(x.encode() + b"\0" for x in ("user", user, "database", user)) + b"\0"
        s.sendall(struct.pack("!I", len(body) + 4) + body)
        reply = s.recv(1024)
        if reply[:1] == b"R" and struct.unpack("!I", reply[5:9])[0] == 3:
            password = env["DB_PASSWORD"].encode() + b"\0"
            s.sendall(b"p" + struct.pack("!I", len(password) + 4) + password)
            reply = s.recv(1024)
        if reply[:1] != b"R":
            fields = [f[1:].decode() for f in reply[5:].split(b"\0") if f[:1] == b"M"]
            raise RuntimeError(f"database {host} refused the login: {' '.join(fields)}")


def check_cache():
    host, port = env["CACHE_ADDR"].split(":")
    with socket.create_connection((host, int(port)), 2) as s:
        s.sendall(b"PING\r\n")
        if not s.recv(64).startswith(b"+PONG"):
            raise RuntimeError("cache did not answer PING")


def check_settings():
    """Read this app's settings from the Kubernetes API with its service account."""
    path = "/var/run/secrets/kubernetes.io/serviceaccount/"
    namespace, token = open(path + "namespace").read(), open(path + "token").read()
    url = f"https://kubernetes.default.svc/api/v1/namespaces/{namespace}/configmaps/{env['SETTINGS_CONFIGMAP']}"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        urllib.request.urlopen(request, timeout=3, context=ssl.create_default_context(cafile=path + "ca.crt")).read()
    except urllib.error.HTTPError as error:
        raise RuntimeError(json.loads(error.read())["message"])


def check_upstream(address):
    """An upstream is address=name; the name catches a service that reaches the wrong app."""
    url, _, expected = address.partition("=")
    try:
        answer = json.loads(urllib.request.urlopen(url, timeout=4).read())
    except urllib.error.HTTPError as error:
        answer = json.loads(error.read())
        raise RuntimeError(f"{url} answered {error.code}: {answer.get('error')}")
    if answer["app"] != expected:
        raise RuntimeError(f"{url} was answered by {answer['app']}, expected {expected}")


def problems():
    checks = [(f"upstream {a.split('=')[0]}", lambda a=a: check_upstream(a)) for a in env.get("UPSTREAMS", "").split(",") if a]
    checks += [("database", check_database)] * ("DB_HOST" in env) + [("cache", check_cache)] * ("CACHE_ADDR" in env)
    checks += [("settings", check_settings)] * ("SETTINGS_CONFIGMAP" in env)
    if "DATA_DIR" in env:
        checks.append(("storage", lambda: open(os.path.join(env["DATA_DIR"], "heartbeat"), "w").write(str(time.time()))))
    found = []
    for name, check in checks:
        try:
            check()
        except Exception as error:
            found.append(f"{name}: {error}")
    return found


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        found = problems() if self.path == "/" else []
        status = 404 if self.path not in ("/", "/healthz", "/ready") else 502 if found else 200
        for problem in found:
            log(f"ERROR {problem}")
        body = json.dumps({"app": NAME, "ok": status == 200, "error": "; ".join(found)}).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    if "PORT" in env:
        log(f"listening on port {env['PORT']}")
        http.server.ThreadingHTTPServer(("", int(env["PORT"])), Handler).serve_forever()
    for attempt in range(5):  # a worker: it needs its dependencies, but tolerates a slow start
        if not (found := problems()):
            break
        time.sleep(1)
    while not found:
        log("processed batch")
        time.sleep(10)
        found = problems()
    log(f"FATAL {'; '.join(found)}")
    sys.exit(1)
