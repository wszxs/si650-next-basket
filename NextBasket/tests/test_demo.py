import sys
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import Engine, METHODS
from web_demo import server


class DemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Engine()

    def test_custom(self):
        e = self.e
        self.assertEqual(e.parse("85099C,85099C | 22386"), e.parse("85099c|22386"))
        for text in ("!", "|", "85099C||22386"):
            with self.assertRaises(ValueError):
                e.parse(text)
        with self.assertRaises(ValueError):
            e.run(text="22386",replay=True)
        self.assertIn("85099C",[p["product_id"] for p in e.find("baroque black white")])
        for method in METHODS:
            rows, target, history = e.run(text="85099C,22386 | 85099C,20725",method=method)
            self.assertEqual(20,len({p["product_id"] for p in rows}))
            self.assertIsNone(target)

    def test_saved_cases(self):
        for case in self.e.saved:
            for method in METHODS:
                rows, target, history = self.e.run(case=case,method=method,replay=True)
                self.assertEqual(target["history_baskets"],len(history))
                self.assertEqual(target["rankings"][method],[p["product_id"] for p in rows])
        self.assertEqual(self.e.run("A1")[0][0]["product_id"],"85099C")
        self.assertEqual(self.e.run("A2",method="discovery")[0][-1]["product_id"],"85099B")
        self.assertEqual(self.e.run("A2",method="semantic")[0][0]["product_id"],"85099B")

    def test_web(self):
        with server(self.e, METHODS, 0) as http:
            worker = threading.Thread(target=http.serve_forever,daemon=True)
            worker.start()
            try:
                for query, needle in [("", "Live CPU inference"), ("case=A2&model=discovery&mode=saved","1/1"),
                                      ("case=custom&history=85099C%7C22386&q=mirror","My own baskets"),
                                      ("case=custom&history=%3Cbad%3E","Unknown product &lt;bad&gt;")]:
                    with urlopen(f"http://127.0.0.1:{http.server_port}/?{query}", timeout=20) as response:
                        text=response.read().decode()
                        self.assertIn(needle, text)
                        self.assertEqual(0 if "Unknown" in needle else 20,text.count('<tr class='))
                        self.assertNotIn("<bad>",text)
            finally:
                http.shutdown()
                worker.join()

