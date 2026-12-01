"""Build/check a shared release manifest while preserving the two supported branch variants."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

VARIANT = {
    'skills/image-case-retrieval/SKILL.md',
    'skills/image-case-retrieval/scripts/lexical_search.py',
    'skills/image-case-retrieval/scripts/score_weighted.py',
    'skills/image-case-retrieval/scripts/three_labels.py',
    'skills/image-case-retrieval/tests/test_three_labels.py',
}
MANIFEST = 'release/manifest.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked(root):
    data = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z']).decode('utf8')
    return {p for p in data.split('\0') if p and p != MANIFEST}


def hashes(root, paths):
    # Git objects are the distributable bytes. Working-tree CRLF conversion must
    # not make an otherwise identical Windows checkout a different release.
    paths = sorted(paths)
    raw = subprocess.check_output(['git','-C',str(root),'cat-file','--batch'],
                                  input=''.join('HEAD:'+p+'\n' for p in paths).encode('utf8'))
    offset = 0
    result = {}
    for path in paths:
        end = raw.index(b'\n',offset)
        header = raw[offset:end].split()
        if len(header) != 3 or header[1] != b'blob':
            raise ValueError('Commit release source files before building: '+path)
        size = int(header[2]);offset=end+1
        result[path] = hashlib.sha256(raw[offset:offset+size]).hexdigest()
        offset += size+1
    return result


def build(main, three, release_id):
    left, right = tracked(main), tracked(three)
    common = left - VARIANT
    if common != right - VARIANT:
        raise ValueError('Different common tracked files; merge main into three_labels first')
    main_hashes, three_hashes = hashes(main,left), hashes(three,right)
    if any(main_hashes[p] != three_hashes[p] for p in common):
        raise ValueError('Common contents differ between branches')
    shared = {p: main_hashes[p] for p in sorted(common)}
    variants = {name: {p: values[p] for p in sorted(files & VARIANT)}
                for name, values, files in [('main',main_hashes,left), ('three_labels',three_hashes,right)]}
    body = {'schema':1, 'release_id':release_id,
            'shared_files':shared, 'branch_files':variants}
    body['content_sha256'] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    for root in [main, three]:
        path = root/MANIFEST
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body, ensure_ascii=False, indent=2)+'\n', encoding='utf8', newline='\n')
    print('Built identical manifests for main and three_labels')


def check(root, branch):
    value = json.loads((root/MANIFEST).read_text(encoding='utf8'))
    expected = {**value['shared_files'], **value['branch_files'][branch]}
    if set(expected) != tracked(root):
        raise ValueError('Release file coverage differs from the tracked tree')
    actual = hashes(root,set(expected))
    for path, digest in expected.items():
        if actual[path] != digest:
            raise ValueError('Release file drift: '+path)
    print('Verified release',value['release_id'],branch,len(expected),'files')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--main-root', type=Path)
    parser.add_argument('--three-root', type=Path)
    parser.add_argument('--release-id')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--branch', choices=['main','three_labels'])
    args = parser.parse_args()
    if args.build:
        if not args.main_root or not args.three_root or not args.release_id:
            parser.error('--build requires both worktrees and --release-id')
        build(args.main_root,args.three_root,args.release_id)
    else:
        if not args.branch:
            parser.error('--branch is required when checking')
        check(args.root,args.branch)
