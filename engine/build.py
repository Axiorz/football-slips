"""Builds ../index.html from data/week.json and template.html."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data", "week.json")))
page = open(os.path.join(HERE, "template.html")).read().replace("__DATA__", json.dumps(d, default=float).replace("</", "<\\/"))
out = os.path.join(os.path.dirname(HERE), "index.html")
tmp = out + ".tmp"
open(tmp, "w").write(page); os.replace(tmp, out)
print("Saved:", out)
