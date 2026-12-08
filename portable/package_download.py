"""Zip only public program files. The launcher's writable directories are excluded by construction."""
import argparse
import hashlib
import zipfile
from pathlib import Path

def pack(root,target,sources):
    names=("start.cmd","start.ps1","runtime.sha256","runtime.tar.gz","desktop","README.md","LICENSE","NOTICE","THIRD_PARTY_NOTICES.md")
    temp=target.with_suffix(".part")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as archive:
        for name in names:
            base=root/name
            if not base.exists():
                raise FileNotFoundError(base)
            for f in ([base] if base.is_file() else sorted(base.rglob("*"))):
                if f.is_file():
                    archive.write(f, "MatWorkbench/"+f.relative_to(root).as_posix(),
                                  compress_type=zipfile.ZIP_STORED if f.name=="runtime.tar.gz" else zipfile.ZIP_DEFLATED)
        for f in sources:
            archive.write(f, "MatWorkbench/sources/"+f.name,compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(temp) as archive:
        bad=archive.testzip()
        if bad:
            raise RuntimeError(bad)
    temp.replace(target)
    with target.open("rb") as stream:
        target.with_suffix(".sha256").write_text(hashlib.file_digest(stream,"sha256").hexdigest()+"  "+target.name+"\n",encoding="ascii")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("sources",nargs="+",type=Path)
    args=p.parse_args()
    pack(args.root,args.target,args.sources)
