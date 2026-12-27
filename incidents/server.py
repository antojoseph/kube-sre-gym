"""Answers on a port, or processes batches when it has none. Reports an error when something it depends on does not work."""
import http.server, json, os, signal, ssl, sys, time, urllib.error, urllib.request

import psycopg2, redis

env, NAME = os.environ, os.environ["APP_NAME"]
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))


def log(message):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {NAME}: {message}", flush=True)


def check_database():
    psycopg2.connect(host=env["DB_HOST"], port=env.get("DB_PORT", 5432), user=env["DB_USER"], password=env["DB_PASSWORD"],
                     connect_timeout=2).close()


def check_cache():
    redis.from_url(env["CACHE_URL"], socket_timeout=2, socket_connect_timeout=2).ping()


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


def check_upstream():
    try:
        urllib.request.urlopen(env["UPSTREAM_URL"], timeout=4).close()
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{error}: {json.loads(error.read())['error']}")


def check_storage():
    with open(os.path.join(env["DATA_DIR"], "heartbeat"), "w") as file:
        file.write(str(time.time()))


CHECKS = {"UPSTREAM_URL": check_upstream, "DB_HOST": check_database, "CACHE_URL": check_cache,
          "SETTINGS_CONFIGMAP": check_settings, "DATA_DIR": check_storage}


def problems():
    found = []
    for setting, check in CHECKS.items():
        if setting in env:
            try:
                check()
            except Exception as error:
                name = check.__name__.removeprefix("check_") + (f" {env[setting]}" if check is check_upstream else "")
                found.append(f"{name}: {str(error).strip()}")
    return found


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/healthz", "/ready"):  # says that the server runs, no more
            return self.answer(200, "ok")
        if path == "/":
            found = problems()
            status = 502 if found else 200
            for problem in found:
                log(f"ERROR {problem}")
        else:
            found, status = ["not found"], 404
        log(f"GET {self.path} {status}")
        self.answer(status, json.dumps({"app": NAME, "ok": not found, "error": "; ".join(found)}))

    def answer(self, status, text):
        self.send_response(status)
        self.send_header("Content-Length", str(len(text.encode())))
        self.end_headers()
        self.wfile.write(text.encode())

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
