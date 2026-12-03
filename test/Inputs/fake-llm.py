#!/usr/bin/env python3
# A fake OpenAI-compatible endpoint for tests of the agent naming jobs:
#   fake-llm.py LOG -- COMMAND...    ({port} in COMMAND is the port)
# serves on a free local port while COMMAND runs and exits with its status.
# Answers: methods that build strings from bytes are "decrypt_string",
# others "do work"; classes with a decryptString method "StringDecryptor",
# others "Helper"; native functions "do work" (with variable names when
# asked for them). Every request's user message is appended to LOG.
import json, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

log_path = sys.argv[1]
cmd = sys.argv[sys.argv.index("--") + 1:]

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"data": [{"id": "fake"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system = req["messages"][0]["content"]
        user = req["messages"][1]["content"]
        with open(log_path, "a") as f:
            f.write(user + "\n=====\n")
        if "JavaScript function" in system:
            # name the function doWork and its parameters param1, param2, ...
            # (from the first parameter list); one unknown variable and one
            # keyword, which must be dropped
            import re
            m = re.search(r"\(([^)]*)\)", user)
            params = [x.strip() for x in m.group(1).split(",")] if m else []
            params = [x for x in params if re.fullmatch(r"[A-Za-z_$][\w$]*", x)]
            vars_ = {p: "param%d" % (i + 1) for i, p in enumerate(params)}
            vars_["noSuchVariable"] = "x"
            if params:
                vars_[params[0]] = vars_[params[0]]
            ans = {"name": "doWork", "comment": "fake: doWork", "confidence": 0.8, "variables": vars_}
            if len(params) > 1:
                ans["variables"][params[1]] = "class"  # a keyword: refused
            self.reply({"choices": [{"message": {"content": json.dumps(ans)}}]})
            return
        if "name classes" in system:
            name = "StringDecryptor" if "decryptString" in user else "Helper"
        else:
            name = "decrypt_string" if "new String(" in user or "[B" in user else "do work"
        ans = {"name": name, "comment": "fake: " + name, "confidence": 0.8}
        # Native naming with variables: name the first two parameters
        # (x86-64 SysV or AArch64 registers), one bad entry, one keyword.
        if "Also name its parameters" in system:
            ans["variables"] = {"rdi": "first_arg", "rsi": "second_arg", "x0": "first_arg",
                                "x1": "second_arg", "nosuchvar": "x", "rdx": "int"}
        self.reply({"choices": [{"message": {"content": json.dumps(ans)}}]})

server = HTTPServer(("127.0.0.1", 0), Handler)
port = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()
status = subprocess.call([a.replace("{port}", str(port)) for a in cmd])
server.shutdown()
sys.exit(status)
