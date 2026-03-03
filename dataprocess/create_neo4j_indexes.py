#!/usr/bin/env python3
import argparse
from neo4j import GraphDatabase
from typing import List

INDEX_STATEMENTS: List[str] = [
    # dataset label scope
    "CREATE INDEX IF NOT EXISTS FOR (n:physics) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:goodreads) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:dblp) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:amazon) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:biomedical) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:chemistry) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:materials_science) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:medicine) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:biology) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:legal) ON (n.id)",

    # biomedical
    

    # amazon extra
    "CREATE INDEX IF NOT EXISTS FOR (n:item) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:brand) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:amazon) ON (n.title)",
    "CREATE INDEX IF NOT EXISTS FOR (n:amazon) ON (n.name)",

    # goodreads extra
    "CREATE INDEX IF NOT EXISTS FOR (n:book) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:author) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:publisher) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:series) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:series) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:goodreads) ON (n.title)",
    "CREATE INDEX IF NOT EXISTS FOR (n:goodreads) ON (n.name)",

    # legal extra
    "CREATE INDEX IF NOT EXISTS FOR (n:opinion) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:opinion_cluster) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:docket) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:court) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:legal) ON (n.syllabus)",
    "CREATE INDEX IF NOT EXISTS FOR (n:legal) ON (n.pacer_case_id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:legal) ON (n.case_name)",
    "CREATE INDEX IF NOT EXISTS FOR (n:legal) ON (n.full_name)",

    # biomedical extra
    "CREATE INDEX IF NOT EXISTS FOR (n:biomedical) ON (n.name)",

    # ample extra
    "CREATE INDEX IF NOT EXISTS FOR (n:paper) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:author) ON (n.id)",
    "CREATE INDEX IF NOT EXISTS FOR (n:venue) ON (n.id)",

    #chemistry extra
    "CREATE INDEX IF NOT EXISTS FOR (n:chemistry) ON (n.title)",
    "CREATE INDEX IF NOT EXISTS FOR (n:chemistry) ON (n.name)",

    # materials_science extra
    "CREATE INDEX IF NOT EXISTS FOR (n:materials_science) ON (n.title)",
    "CREATE INDEX IF NOT EXISTS FOR (n:materials_science) ON (n.name)",

    # medicine extra
    "CREATE INDEX IF NOT EXISTS FOR (n:medicine) ON (n.title)",
    "CREATE INDEX IF NOT EXISTS FOR (n:medicine) ON (n.name)",

    # physics extra
    "CREATE INDEX IF NOT EXISTS FOR (n:physics) ON (n.title)",
    "CREATE INDEX IF NOT EXISTS FOR (n:physics) ON (n.name)",

    # biology extra
    "CREATE INDEX IF NOT EXISTS FOR (n:biology) ON (n.title)",
    "CREATE INDEX IF NOT EXISTS FOR (n:biology) ON (n.name)",

    # dblp extra
    "CREATE INDEX IF NOT EXISTS FOR (n:dblp) ON (n.title)",
    "CREATE INDEX IF NOT EXISTS FOR (n:dblp) ON (n.name)",

]

def run_queries(uri: str, user: str, password: str, database: str, queries: List[str]) -> None:
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        with driver.session(database=database) as session:
            for q in queries:
                q = q.strip().rstrip(";")
                if not q:
                    continue
                print(f"-> {q}")
                session.run(q).consume()
        print("[OK] All index statements executed.")
    finally:
        driver.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default="bolt://localhost:7687", help="e.g. bolt://localhost:7687")
    ap.add_argument("--user", required=True)
    ap.add_argument("--password", required=True)
    ap.add_argument("--db", default="neo4j", help="database name (default: neo4j)")
    args = ap.parse_args()

    run_queries(args.uri, args.user, args.password, args.db, INDEX_STATEMENTS)

if __name__ == "__main__":
    main()
