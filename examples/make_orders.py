"""Makes orders.csv: 3,000 invented orders of an invented shop, with the usual problems in it (repeated rows, test orders)."""
import csv
import datetime as dt
import os
import random

random.seed(11)
rows = []
for i in range(3000):
    day = dt.date(2023, 1, 1) + dt.timedelta(days=int(730 * random.random() ** 0.85))
    product, price = random.choices([("Laptop", 640), ("Phone", 410), ("Tablet", 230), ("Headphones", 60), ("Camera", 520)], [18, 34, 16, 22, 10])[0]
    city = random.choices(["Cairo", "Giza", "Alexandria", "Tanta", "Aswan"], [40, 22, 20, 11, 7])[0]
    channel = random.choices(["Online", "Shop"], [62 if city == "Cairo" else 45, 38 if city == "Cairo" else 55])[0]
    status = random.choices(["Completed", "Cancelled", "Refunded", "Test"], [91, 5, 3, 1])[0]
    quantity = random.choices([1, 2, 3], [80, 15, 5])[0]
    rows.append([1000 + i, day.isoformat(), city, channel, product, status, quantity, round(quantity * price * random.uniform(0.85, 1.15), 2)])
rows.sort(key=lambda r: r[1])
rows += [r[:] for r in random.sample(rows, 17)]  # the same export loaded twice for some orders
with open(os.path.join(os.path.dirname(__file__), "orders.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["order_id", "order_date", "city", "channel", "product", "status", "quantity", "amount"])
    w.writerows(rows)
