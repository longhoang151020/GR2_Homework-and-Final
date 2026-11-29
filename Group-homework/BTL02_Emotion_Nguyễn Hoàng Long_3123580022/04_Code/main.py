"""BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013 (môn Học sâu, ĐH Sài Gòn)

File: main.py
Người phụ trách: Nguyễn Hoàng Long (3123580022)
Nội dung: Điểm vào dòng lệnh: prepare, pilot, train, select, evaluate, figures.
"""
import argparse
from pathlib import Path
from common import CONFIG_IDS

def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest="cmd",required=True)
    commands.add_parser("prepare").add_argument("--csv",type=Path)
    commands.add_parser("pilot")
    commands.add_parser("train").add_argument("code",choices=CONFIG_IDS)
    commands.add_parser("select").add_argument("--runs",nargs=4)
    commands.add_parser("evaluate").add_argument("--output",type=Path)
    commands.add_parser("figures")
    args=parser.parse_args()
    if args.cmd=="prepare":
        from src.data import prepare
        prepare(args.csv)
    elif args.cmd=="pilot":
        from src.training import pilot
        pilot()
    elif args.cmd=="train":
        from src.training import train
        train(args.code)
    elif args.cmd=="select":
        from src.training import select
        select(args.runs)
    elif args.cmd=="evaluate":
        from src.evaluation import evaluate
        evaluate(args.output)
    elif args.cmd=="figures":
        from src.figures import make_figures
        make_figures()

if __name__=="__main__":
    main()
