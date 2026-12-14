from pathlib import Path
import argparse
from sentinel import run, ROOT
if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Run all nine agents')
    parser.add_argument('--data',type=Path,default=ROOT/'data/titanic.csv')
    parser.add_argument('--out',type=Path,default=ROOT/'artifacts')
    args=parser.parse_args(); run(args.data,args.out)
