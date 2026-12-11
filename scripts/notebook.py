"""Delivery-only notebook entry point; no model search."""
import argparse
from delivery_notebook import build,execute
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--execute",action="store_true");a=p.parse_args();path=build()
    if a.execute:execute(path)
