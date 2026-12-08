# Football slips

Builds a daily and weekly football betting dashboard from public prices and market benchmarks.

- `engine/fetch.py` downloads prices and benchmarks, `engine/engine.py` prices every match, `engine/build.py` writes `index.html`.
- `.github/workflows/refresh.yml` runs the whole thing every hour and publishes the page.
- `serve.py` is the local server used on the owner's computer; the bet log it keeps is not in this repository.

For entertainment only. Nothing here is betting advice, and most multiples lose.
