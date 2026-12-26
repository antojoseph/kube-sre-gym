"""Answers on a port, or processes batches when it has none. Reports an error when something it depends on does not work."""
import http.server, json, os, signal, socket, ssl, struct, sys, time, urllib.error, urllib.request

env, NAME = os.environ, os.environ["APP_NAME"]
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))


def log(message):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {NAME}: {message}", flush=True)


def log_in(connection, user, password):
    """Log in to Postgres, using just the wire protocol. Returns why that failed, or None."""
    def send(kind, body):
        connection.sendall(kind + struct.pack("!I", len(body) + 4) + body)

    replies = connection.makefile("rb")
    send(b"", struct.pack("!I", 196608) + f"user\0{user}\0database\0{user}\0\0".encode())
    while head := replies.read(5):
        kind, size = struct.unpack("!cI", head)
        body = replies.read(size - 4)
        if kind == b"Z":  # ready for queries
            return None
        if kind == b"E":
            fields = {f[:1]: f[1:].decode() for f in body.split(b"\0")}
            return f"{fields[b'S']}:  {fields[b'M']}"
        if kind == b"R" and (method := struct.unpack("!I", body[:4])[0]) == 3:
            send(b"p", password.encode() + b"\0")
        elif kind == b"R" and method != 0:
            return f"authentication method {method} not supported"
    return "server closed the connection unexpectedly"


def check_database():
    """Errors read like those of libpq."""
    host, port = env["DB_HOST"], int(env.get("DB_PORT", 5432))
    try:
        address = socket.gethostbyname(host)
    except socket.gaierror as error:
        raise RuntimeError(f'could not translate host name "{host}" to address: {error.strerror}')
    try:
        with socket.create_connection((address, port), 2) as connection:
            failure = log_in(connection, env["DB_USER"], env["DB_PASSWORD"])
    except TimeoutError:
        failure = "timeout expired"
    except OSError as error:
        failure = error.strerror
    if failure:
        server = f'"{host}"' if host == address else f'"{host}" ({address})'
        raise RuntimeError(f"connection to server at {server}, port {port} failed: {failure}")


def check_cache():
    """Errors read like those of redis-py."""
    address = env["CACHE_ADDR"]
    if address.count(":") != 1:
        raise RuntimeError(f"address {address}: {'too many colons' if ':' in address else 'missing port'} in address")
    host, port = address.split(":")
    step = "connecting to server"
    try:
        with socket.create_connection((host, int(port)), 2) as connection:
            step = f"reading from {address}"
            connection.sendall(b"PING\r\n")
            reply = connection.recv(1024).decode().strip()
    except TimeoutError:
        raise RuntimeError(f"Timeout {step}")
    except OSError as error:
        raise RuntimeError(f"Error {error.errno} connecting to {address}. {error.strerror}.")
    if reply != "+PONG":
        raise RuntimeError(reply.lstrip("-") or "Connection closed by server.")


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
        raise RuntimeError(f"{error}: {json.loads(error.read()).get('error')}")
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
        error = "; ".join(found) if status != 404 else f"there is no page {self.path}"
        body = json.dumps({"app": NAME, "ok": status == 200, "error": error}).encode()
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
