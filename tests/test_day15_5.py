"""Run the SQL and Python printed in Day 15.5 against synthetic ticket logs."""
import contextlib
import io
import re
import sqlite3
import textwrap
import unittest
from pathlib import Path

LESSON = (Path(__file__).resolve().parents[1] / "docs/course/day-15-5.md").read_text(encoding="utf-8")


def snippet(marker):
    block = re.search(r"^    " + re.escape(marker) + r"\n(.*?)^    ```$", LESSON, re.M | re.S)
    if not block:
        raise AssertionError(f"Missing lesson example {marker}")
    return textwrap.dedent(block[1])


class TicketFeatures(unittest.TestCase):
    def test_replay(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE ticket_events(uid, ticket_type, product_id, action, event_day, available_at);
            INSERT INTO ticket_events VALUES
              ('a','adult',1,'expose','2026-10-08','2026-10-08 01:00'),
              ('A','adult',1,'expose','2026-10-10','2026-10-10 01:00'),
              ('A','adult',1,'click','2026-10-14','2026-10-15 01:59'),
              ('A','adult',2,'expose','2026-10-07','2026-10-07 10:00');
        """)
        args = dict(d="2026-10-15", d_minus_7="2026-10-08",
                    freeze_at="2026-10-15 02:00", batch_id=2)
        daily = snippet("-- ut_daily")
        expected = [(2, "A", "adult", 1, 1, 0.5)]
        self.assertEqual(db.execute(daily, args).fetchall(), expected)
        db.executescript("""
            INSERT INTO ticket_events VALUES
              ('A','adult',2,'click','2026-10-14','2026-10-15 02:00'),
              ('A','adult',3,'click','2026-10-14','2026-10-15 02:05'),
              ('A','adult',4,'click','2026-10-15','2026-10-15 01:30'),
              ('A','adult',5,'click','2026-10-16','2026-10-16 10:03');
        """)
        self.assertEqual(db.execute(daily, args).fetchall(), expected)
        db.execute("CREATE TABLE ut_snapshot AS " + daily, args)
        db.executescript("""
            INSERT INTO ut_snapshot VALUES (1,'A','adult',3,1,0.25), (1,'B','adult',1,1,0.5);
            CREATE TABLE published_batches(batch_id, published_at);
            INSERT INTO published_batches VALUES (1,'2026-10-14 08:00'), (2,'2026-10-15 08:00');
            CREATE TABLE exposures(exposure_id, uid, ticket_type, scored_at, sample_day);
            INSERT INTO exposures VALUES
              (1,'a','adult','2026-10-15 07:59','2026-10-15'),
              (2,'a','adult','2026-10-15 08:00','2026-10-15'),
              (3,'b','adult','2026-10-15 08:01','2026-10-15'),
              (4,'a','child','2026-10-15 08:01','2026-10-15');
        """)
        result = db.execute(snippet("-- ut_replay"), args).fetchall()
        self.assertCountEqual(result, [(1, 1, 1, 0.25), (2, 2, 1, 0.5),
                                      (3, 2, 0, 0.0), (4, 2, 0, 0.0)])

    def test_metrics(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(snippet("# ut_pairs"), {})
        self.assertEqual(output.getvalue().splitlines(),
                         ["0.3333 0.5000", "0.6667 0.5000", "0.8333 1.0000"])

    def test_daily_order_changes_role(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE valid_orders(d, orderdate, order_id, uid, product_id, ticket_type, amount);
            CREATE TABLE exposures(sample_day, exposure_id, uid, product_id, ticket_type);
        """)
        for day in range(15, 20):
            db.execute("INSERT INTO exposures VALUES (?,?,'u','D1','adult')", (day, day))
            for order_day, product, amount in [(10, 'A', 100), (14, 'B', 200),
                                               (16, 'D1', 399), (18, 'C', 299)]:
                if order_day < day:
                    db.execute("INSERT INTO valid_orders VALUES (?,?,?,'u',?,'adult',?)",
                               (day, order_day, order_day, product, amount))
        for day, count, gmv, label in [(15, 2, 300, 0), (16, 2, 300, 1),
                                       (17, 3, 699, 0), (18, 3, 699, 0)]:
            args = dict(d=day, d_minus_30=day-30, x_version=day, y_version=day+1)
            self.assertEqual(db.execute(snippet("-- daily_sample"), args).fetchall(),
                             [(day, "D1", count, gmv, label)])

    def test_candidate_history(self):
        lesson = (Path(__file__).resolve().parents[1] / "docs/course/day-16.md").read_text(encoding="utf-8")
        sql = lesson.split("-- candidate_history\n", 1)[1].split("```", 1)[0]
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE valid_order_items(order_day, order_id, product_id);
            CREATE TABLE attributed_search(exposure_day, normalized_query, product_id, click_label, order_label);
            CREATE TABLE candidates(request_id, normalized_query, product_id);
            INSERT INTO candidates VALUES ('R10','门票','D1'), ('R10','门票','D2');
            INSERT INTO attributed_search VALUES (16,'门票','D1',1,1);
            INSERT INTO valid_order_items VALUES (16,2001,'D1');
        """)
        for item, n in [('D1', 1000), ('D2', 600)]:
            db.executemany("INSERT INTO valid_order_items VALUES (14,?,?)",
                           ((f"{item}-{i}", item) for i in range(n)))
        for query, item, n, clicks, orders in [
            ('门票', 'D1', 2000, 300, 100), ('门票', 'D2', 500, 40, 10),
            ('快通', 'D1', 1000, 100, 10), ('快通', 'D2', 400, 80, 40),
        ]:
            db.executemany("INSERT INTO attributed_search VALUES (14,?,?,?,?)",
                           ((query, item, i < clicks, i < orders) for i in range(n)))

        def replay(query):
            db.execute("UPDATE candidates SET normalized_query = ?", (query,))
            return sorted(db.execute(sql, dict(start_day=-14, d=16, request_id="R10")))

        self.assertEqual(replay('门票'), [('R10', 'D1', 1000, 2000, .15, .05),
                                         ('R10', 'D2', 600, 500, .08, .02)])
        self.assertEqual(replay('快通'), [('R10', 'D1', 1000, 1000, .1, .01),
                                         ('R10', 'D2', 600, 400, .2, .1)])
        self.assertEqual(replay('长尾'), [('R10', 'D1', 1000, 0, None, None),
                                         ('R10', 'D2', 600, 0, None, None)])
