"""Render a markdown file as one self-contained HTML page, for reading in a browser.

    python dev/process/md_to_html.py FILE.md [FILE.md ...]      # writes FILE.html beside each

Tables, code and headings get plain styling; nothing is fetched from the network. Needs `markdown-it-py`
(it comes with the docs tools).
"""
import html
import pathlib
import re
import sys

from markdown_it import MarkdownIt

STYLE = """
body { font: 16px/1.55 system-ui, sans-serif; color: #1c1c1c; background: #fcfcfa; margin: 0; }
main { max-width: 62rem; margin: 0 auto; padding: 2rem 1.5rem 4rem; }
h1 { font-size: 1.7rem; margin: 0 0 .4rem; }
h2 { font-size: 1.3rem; margin: 2.2rem 0 .6rem; padding-top: .8rem; border-top: 1px solid #ddd; }
h3 { font-size: 1.08rem; margin: 1.5rem 0 .4rem; }
p, li { max-width: 46rem; }
table { border-collapse: collapse; margin: 1rem 0; width: 100%; font-size: .94rem; }
th, td { border: 1px solid #cfcfc8; padding: .45rem .65rem; text-align: left; vertical-align: top; }
th { background: #eeeee8; }
tr:nth-child(even) td { background: #f6f6f1; }
code { font: .9em ui-monospace, monospace; background: #eeeee8; padding: .08em .3em; border-radius: 3px; }
pre { background: #f0f0ea; padding: .8rem 1rem; overflow-x: auto; border-radius: 4px; }
pre code { background: none; padding: 0; }
blockquote { margin: 1rem 0; padding: .1rem 1rem; border-left: 4px solid #b9b9ae; color: #444; }
nav { font-size: .92rem; margin: .6rem 0 1.4rem; }
nav a { margin-right: 1rem; }
.note { background: #fff7dc; border: 1px solid #e6d79a; padding: .6rem .9rem; border-radius: 4px; max-width: 46rem; }
"""


def render(markdown_text, title, nav=''):
    body = MarkdownIt('commonmark').enable('table').render(markdown_text)
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>%s</title><style>%s</style></head><body><main>%s%s</main></body></html>\n'
            % (html.escape(title), STYLE, nav, body))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        source = pathlib.Path(name)
        text = source.read_text()
        heading = re.search(r'^# (.+)$', text, flags=re.M)
        source.with_suffix('.html').write_text(render(text, heading.group(1) if heading else source.stem))
        print('wrote', source.with_suffix('.html'))
