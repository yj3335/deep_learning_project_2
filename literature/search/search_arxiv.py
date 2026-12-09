"""Run the review-2 arXiv queries, save raw Atom XML to sources/, and write a deduplicated records.tsv.

Usage: python3 search_arxiv.py queries.tsv [more.tsv ...]   (columns: category<TAB>label<TAB>arXiv search_query<TAB>max_results)
Re-running skips queries whose raw file already exists (the arXiv API asks for >= 3 s between calls).
"""
import csv
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE / 'sources'
NS = {'a': 'http://www.w3.org/2005/Atom'}


def fetch(query, n):
    url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode(
        {'search_query': query, 'start': 0, 'max_results': n, 'sortBy': 'relevance'})
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def parse(xml):
    root = ET.fromstring(xml)
    total = root.find('{http://a9.com/-/spec/opensearch/1.1/}totalResults')
    out = []
    for e in root.findall('a:entry', NS):
        aid = e.find('a:id', NS).text.rsplit('/abs/', 1)[-1].rsplit('v', 1)[0]
        clean = lambda s: ' '.join((s or '').split())
        out.append({'id': aid, 'title': clean(e.find('a:title', NS).text), 'year': e.find('a:published', NS).text[:4],
                    'abstract': clean(e.find('a:summary', NS).text)})
    return int(total.text) if total is not None else -1, out


def main(qfiles):
    SRC.mkdir(exist_ok=True)
    rows = [r for qf in qfiles for r in csv.reader(open(qf), delimiter='\t') if r and not r[0].startswith('#')]
    log = HERE / 'searches.tsv'
    new_log = not log.exists()
    recs = {}
    with open(log, 'a') as lf:
        if new_log:
            lf.write('date\tcategory\tlabel\tquery\tmax\ttotal_hits\treturned\n')
        for cat, label, q, n in rows:
            raw = SRC / f'{label}.xml'
            if not raw.exists():
                raw.write_bytes(fetch(q, int(n)))
                total, ents = parse(raw.read_bytes())
                lf.write(f'{date.today()}\t{cat}\t{label}\t{q}\t{n}\t{total}\t{len(ents)}\n')
                time.sleep(3.5)
            total, ents = parse(raw.read_bytes())
            for e in ents:
                r = recs.setdefault(e['id'], dict(e, hits=[]))
                r['hits'].append(f'{cat}:{label}')
    with open(HERE / 'records.tsv', 'w') as f:
        f.write('id\tyear\ttitle\thits\tabstract\n')
        for r in sorted(recs.values(), key=lambda r: r['id']):
            f.write(f"{r['id']}\t{r['year']}\t{r['title']}\t{','.join(r['hits'])}\t{r['abstract']}\n")
    print(len(rows), 'queries;', len(recs), 'unique records')


if __name__ == '__main__':
    main(sys.argv[1:])
