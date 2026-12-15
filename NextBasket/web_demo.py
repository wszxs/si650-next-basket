"""Local, read-only, server-rendered interface. Only the Python standard library is needed here."""
from html import escape as esc
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

CSS = """
*{box-sizing:border-box}body{margin:0;color:#173443;background:#f4f7f7;font:15px/1.46 'Segoe UI',Arial,sans-serif}
header{background:#112e40;color:white;padding:22px max(calc((100% - 1180px)/2),4%)}
header div{color:#97ddd2;font-size:12px;font-weight:bold;letter-spacing:2px}h1{margin:2px 0;font-size:28px}
main{width:min(1180px,92%);display:grid;grid-template-columns:300px 1fr;gap:22px;margin:24px auto}
section,aside{background:white;border:1px solid #d4e0e3;border-radius:12px;padding:20px;min-width:0;align-self:start}
label,h2{display:block;font-weight:650;margin:0 0 6px;font-size:15px}h2{font-size:21px}p{margin:4px 0 13px}
input,select,textarea,button{width:100%;font:inherit;color:inherit;border:1px solid #bbccd2;border-radius:6px;padding:8px;margin:0 0 14px;background:white}
textarea{resize:vertical;font:14px/1.4 Consolas,monospace;margin-bottom:2px}
button{color:white;cursor:pointer;background:#006d65;border:none;font-weight:600;padding:10px}button:hover{background:#014e49}
small,summary{display:block;color:#526d79;font-size:13px;margin-bottom:12px}summary{display:list-item;cursor:pointer}
details{overflow-wrap:anywhere}hr{border:0;border-top:1px solid #e0e8e9;margin:12px 0 20px}code{font:13px Consolas,monospace}
.bad{color:#913812}.hit{background:#e5f5ed}b,.new{color:#00695c}.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:9px 7px;text-align:left;border-bottom:1px solid #e1eaec}
th{color:#496475;font-size:12px;background:#f4f7f7}td:first-child{color:#526d79;width:34px}
td code{white-space:nowrap}td:nth-child(2){min-width:170px}.stats{display:flex;flex-wrap:wrap;gap:10px 28px;margin:14px 0}
.stats span{font-size:14px}.stats b{font-size:19px;margin-right:4px}.tag{color:#00695c;font-weight:600;font-size:13px}
@media(max-width:800px){main{grid-template-columns:1fr}section,aside{padding:15px}h1{font-size:22px}}
"""
CASES = {"A1":"A1 · Reordering a bag","A2":"A2 · Switching patterns","B":"B · Lost at rank 20",
         "C":"C · Similar cake cases","D":"D · Reordering a doormat","custom":"My own baskets"}


def select(name, title, options, value):
    choices = "".join(f'<option value="{esc(k)}" {"selected" if k == value else ""}>{esc(v)}</option>'
                      for k, v in options.items())
    return f'<label for="{name}">{title}</label><select id="{name}" name="{name}">{choices}</select>'


def render(engine, methods, params):
    case = params.get("case", "A1")
    if params.get("pick")=="random":
        case=engine.choose()
    choices=dict(CASES)
    for alias,r in engine.examples.iterrows():
        choices[alias]=alias+" · "+r["group"].replace("_"," ").title()
    if case.startswith("R") and case[1:].isdigit() and len(case)<=5:
        choices[case]=case+" · Validation basket"
    model = params.get("model", "history_semantic")
    compare = params.get("compare", "exact_semantic")
    mode = params.get("mode", "live")
    query = params.get("q", "").strip()
    content = params.get("history", "85099C,22386 | 85099C,20725")
    search = ""
    if query:
        search = "".join(f'<p><code>{esc(p["product_id"])}</code> {esc(p["description"])}</p>'
                         for p in engine.find(query)) or "<p>No matches.</p>"
    form = (select("case","Purchase history",choices,case)
          + '<button name="pick" value="random">Random validation basket</button>'
          + '<small>V01–V10 are selected examples. R numbers identify a random validation row. Saved validation lists support beam models, SASRec, popularity and repurchase.</small>'
          + f'<label for="history">Custom product IDs</label><textarea id="history" name="history" rows="2">{esc(content)}</textarea>'
          + '<small>Choose My own baskets to use this field. Separate baskets with |, oldest first.</small>'
          + select("model","Rank with",methods,model)
          + select("compare","Compare ranks with",{"none":"No comparison",**methods},compare)
          + select("mode","Source",{"live":"Live CPU inference","saved":"Saved rankings"},mode)
          + '<button>Show recommendations</button><hr><label for="q">Find a product ID</label>'
          + f'<input id="q" name="q" placeholder="Try jumbo bag" value="{esc(query)}"><button>Search catalog</button>'+search)
    try:
        text = content if case == "custom" else ""
        if case == "custom" and not text.strip():
            raise ValueError("Enter at least one basket.")
        replay = mode == "saved"
        rows, record, history = engine.run(case, text, model, replay)
        other = {}
        if compare != "none":
            alt = engine.run(case, text, compare, replay)[0] if compare != model else rows
            other = {p["product_id"]: i for i,p in enumerate(alt,1)}
        hits = sum(p["hit"] for p in rows)
        new = sum(not p["seen"] for p in rows)
        source = "Saved ranking" if replay else "Live CPU inference"
        date = " · "+record["date"] if record else ""
        result = f'<div class="tag">{source} · {esc(choices[case])}{date}</div><h2>{esc(methods[model])}</h2>'
        result += f'<div class="stats"><span><b>{len(history)}</b>prior baskets</span><span><b>{new}/20</b>new to shopper</span>'
        if record:
            result += f'<span><b>{hits}/{len(record["target"])}</b>targets found</span>'
            scores=engine.metrics(rows,record)
            result += f'<span><b>{scores["ndcg_at_10"]:.4f}</b>nDCG@10</span><span><b>{scores["recall_at_20"]:.4f}</b>Recall@20</span>'
        result += "</div>"
        if record and other:
            scores=engine.metrics(alt,record)
            result += f'<small>{esc(methods[compare])} · nDCG@10 {scores["ndcg_at_10"]:.4f} · Recall@20 {scores["recall_at_20"]:.4f}</small>'
        result += '<details><summary>Recent purchases · last three baskets</summary>'
        for j,b in enumerate(history[-3:],1+max(0,len(history)-3)):
            result += f'<p><b>Basket {j}</b> · '+esc(engine.describe(b))+'</p>'
        result += '</details>'
        last = ", ".join(engine.ids[i-1] if i else "UNK" for i in history[-1])
        result += f'<details><summary>View prior purchases · latest basket {esc(last[:56])}{"…" if len(last)>56 else ""}</summary>'
        for j,b in enumerate(history,1):
            result += f'<p><b>{j}</b> &nbsp; '+esc(", ".join(engine.ids[i-1] if i else "UNK" for i in b))+"</p>"
        result += '</details>'
        if record:
            result += '<details open><summary>Actual next basket · evaluation only</summary><p>'+esc(", ".join(record["target"]))+f' · {record["outside_catalog"]} outside the catalog</p></details>'
        if other:
            result += f'<small>Comparison rank shows {esc(methods[compare])}. A dash means outside its top 20.</small>'
        result += '<div class="scroll"><table><thead><tr><th>#</th><th>Product</th><th>Semantic ID</th><th>History</th>'
        if other:
            result += "<th>Comparison rank</th>"
        if record:
            result += "<th>Match</th>"
        result += "</tr></thead><tbody>"
        for n,p in enumerate(rows,1):
            pid = p["product_id"]
            status = "Repeat" if p["seen"] else '<b>New</b>'
            result += (f'<tr class="{"hit" if p["hit"] else ""}"><td>{n}</td><td>{esc(p["description"].title())}'
                       f' <code>{esc(pid)}</code></td><td><code>{p["semantic_code"]}</code></td><td>{status}</td>')
            if other:
                result += f'<td>{other.get(pid,"—")}</td>'
            if record:
                result += "<td><b>Hit</b></td>" if p["hit"] else "<td></td>"
            result += "</tr>"
        result += '</tbody></table></div><p></p><small>Semantic IDs describe the catalog. Only semantic models use them for ranking. New means absent from the full observed history.</small>'
    except ValueError as exc:
        result = '<h2>Check your input</h2><p class="bad">'+esc(str(exc))+'</p>'
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Next basket explorer</title><style>{CSS}</style></head><body>'
            '<header><div>SI 650 &nbsp; / &nbsp; ONLINE RETAIL II</div><h1>What will the shopper buy next?</h1></header>'
            f'<main><aside><form method="get" action="/">{form}</form></aside><section>{result}</section></main></body></html>')


def server(engine, methods, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Do not log basket contents.

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path != "/":
                return self.send_error(404)
            if len(url.query) > 8192:
                return self.send_error(414)
            params = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
            body = render(engine, methods, params).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(engine, methods, port):
    with server(engine, methods, port) as http:
        print(f"Open http://127.0.0.1:{http.server_port}/ in a browser. Stop with Ctrl+C.", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass

