"""Check shared Git objects and the declared binary/three-class differences."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args])


def tree(ref):
    result = {}
    for record in git('ls-tree','-rz','--full-tree',ref).split(b'\0'):
        if not record:
            continue
        meta, path = record.split(b'\t',1)
        result[path.decode('utf8')] = meta.split()[2]
    return result


def check(main, three):
    manifest = json.loads((ROOT/'release/manifest.json').read_text(encoding='utf8'))
    if subprocess.run(['git','-C',str(ROOT),'merge-base','--is-ancestor',main,three]).returncode:
        raise ValueError('three_labels has not incorporated the current main history')
    left, right = tree(main), tree(three)
    for name in manifest['shared_files']:
        if left.get(name) != right.get(name):
            raise ValueError('Common code/data drift: '+name)
    for branch, ref in [('main',main),('three_labels',three)]:
        for path, expected in manifest['branch_files'][branch].items():
            if hashlib.sha256(git('show',ref+':'+path)).hexdigest() != expected:
                raise ValueError('Undeclared variant change: '+branch+'/'+path)
    if git('show',main+':release/manifest.json') != git('show',three+':release/manifest.json'):
        raise ValueError('Release manifests differ between branches')
    print('Verified synchronized common files and preserved binary/three-class variants')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--main-ref', default='origin/main')
    p.add_argument('--three-ref', default='origin/three_labels')
    args = p.parse_args()
    check(args.main_ref,args.three_ref)
