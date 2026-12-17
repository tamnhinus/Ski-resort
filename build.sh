set -e
npx esbuild main.jsx --bundle --minify --format=iife --define:process.env.NODE_ENV='"production"' $EXTRA --loader:.jsx=jsx --jsx=automatic --outfile=out.js --log-level=warning
python3 - <<'PY'
js=open('out.js').read()
html='''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Snowli Valley Ski Resort — Ski Simulator</title>
<style>html,body{margin:0;height:100%;overflow:hidden;background:#cfdbe8}#root{height:100%}</style></head>
<body><div id="root"></div><script>'''+js.replace('</script>','<\\/script>')+'''</script></body></html>'''
open('index.html','w').write(html)
PY
