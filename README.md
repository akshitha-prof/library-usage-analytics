# Library Management System — Operational Analytics

**Author:** Akshitha Deshagouni
**Tools:** Python, Pandas, Matplotlib, Seaborn, MySQL
**Domain:** EdTech / Campus Library Operations

---

## Background

I built and deployed a full-stack **AI-powered Library Management System** at Vignan's Institute of Management and Technology for Women (VMTW), actively used by **600+ students and staff**.

**System Stack:**
| Layer | Technology |
|---|---|
| Frontend | React.js + Tailwind CSS |
| Backend | Node.js + Express.js |
| Database | MySQL |
| Authentication | Firebase (role-based: Student / Librarian / Admin) |
| Barcode Scanning | QuaggaJS (camera-based, browser) |
| SMS Alerts | Twilio API |
| Push Notifications | Firebase Cloud Messaging (FCM) |
| AI Recommendations | TensorFlow (borrowing history model) |

This project adds the **analytics layer** on top of that live system — extracting operational data from MySQL, cleaning it in Python, and visualizing it to present findings to college administration.

---

## Database Tables Analyzed

| Table | Rows | Description |
|---|---|---|
| users (students) | 624 | Department, year, gender, join date |
| books | 300 | ISBN, title, author, genre, availability |
| transactions | 4,200 | Issue/return via barcode or manual |
| reservations | 980 | Approval pipeline per request |
| notifications | 3,100 | SMS (Twilio) + FCM delivery logs |
| recommendations | 2,400 | TensorFlow AI suggestions + acceptance |

---

## Dashboard Preview

![Library Dashboard](library_dashboard.png)

---

## Key Findings

| Metric | Value |
|---|---|
| Active Borrowers | 624 / 624 (100%) |
| Total Transactions | 4,200 |
| Barcode Scan Rate (QuaggaJS) | 81.9% |
| Overdue Rate | 72.8% |
| Fines Collected | ₹13,718 |
| Reservation Approval Rate | 61.0% |
| SMS/FCM Delivery Rate | 94.2% |
| AI Recommendation Acceptance | 37.7% |
| Peak Usage | Mondays, 2–3 PM |
| Most Borrowed Book | AI: A Modern Approach |

---

## Gaps Identified & Recommendations

| Gap | Evidence | Fix |
|---|---|---|
| No admin analytics dashboard | Future Scope (Chapter 9) | This project IS that fix |
| 159 pending reservations | Librarian bottleneck | Auto-approve if book available >24h |
| No rejection reason stored | reservations table schema | Add `rejection_reason VARCHAR(200)` |
| 179 undelivered notifications | Twilio/FCM logs | Add retry + delivery webhook tracking |
| Low AI acceptance in Civil, AI & DS | Dept-wise analysis | Add "Not Relevant" feedback to retrain model |
| No dead stock tracking | books table schema | Add `last_issued_date` column |

---

## How to Run

```bash
pip install pandas numpy matplotlib seaborn
python library_analytics.py
```

Outputs:
- `library_dashboard.png` — 10-chart operational dashboard
- `transactions.csv`, `students.csv`, `books.csv` — MySQL exports
- `reservations.csv`, `notifications.csv`, `recommendations.csv`

---

## Skills Demonstrated

- Real-world production system analytics (not Kaggle data)
- Data extraction from MySQL + Python EDA pipeline
- Multi-module analytics: circulation, notifications, AI, reservations
- Gap identification and schema improvement recommendations
- Stakeholder-ready dashboard design
