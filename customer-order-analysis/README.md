# Analyzing Customer Orders Using Python

A beginner-friendly **Course-End Project** that analyzes a fictional customer
order dataset using only Python's built-in data structures and standard
library. The project demonstrates lists, tuples, dictionaries, sets, loops,
conditionals, list comprehensions, sorting, and basic business analysis.

> **Important:** All names, orders, and prices in this project are fictional.
> The project measures **revenue**, not **profit**. Product cost data is not
> included, so profit and margin are not calculated.

---

## Project Overview

The program answers practical business questions:

- How much has each customer spent, and how should each customer be classified?
- Which product category generates the most revenue?
- Which products and categories are present in the dataset?
- Who are the top three highest-spending customers?
- Which products are purchased most often?
- Which customers buy across multiple categories?
- Which customers buy both electronics and clothing?
- What actions do these results suggest?

The analysis runs entirely in the terminal and produces a readable report.

---

## Project Structure

```text
customer-order-analysis/
├── main.py                  # Complete analysis program
├── README.md                # Project documentation
└── report/
    └── project-report.pdf   # Professional project report
```

---

## Requirements

- Python 3.8 or newer
- No third-party packages
- No database, pandas, NumPy, or web framework

Only the Python standard library is used.

---

## How to Run

From the project directory:

```bash
python3 main.py
```

On Windows, use:

```bash
python main.py
```

The program prints:

1. Dataset summary
2. Customer spending summary and classification
3. Customer classification counts
4. Revenue by product category
5. Unique products and categories
6. Product purchase frequency
7. Top three customers
8. Customers by category and cross-category findings
9. Business insights and recommendations
10. Self-check confirmation

---

## Dataset

The dataset is defined directly in `main.py`.

| Item | Value |
|---|---|
| Customers | 10 |
| Orders | 26 |
| Product categories | 5 |
| Unique products | 17 |
| Total revenue | $2,939.00 |

### Customers

Aarav Sharma, Bianca Rossi, Chen Wei, Diana Okafor, Ethan Miller,
Fatima Noor, Gabriel Silva, Hana Sato, Isabella Cruz, Jonas Weber.

### Product Categories and Products

| Category | Products |
|---|---|
| Electronics | Laptop, Smartphone, Headphones, Smartwatch, Keyboard |
| Clothing | Jacket, Sneakers, T-Shirt, Jeans, Scarf |
| Home | Coffee Maker, Desk Lamp, Blender |
| Books | Python Guide, Data Science Handbook |
| Sports | Yoga Mat, Water Bottle |

Each order is stored as a tuple:

```python
(customer_name, product, price, category)
```

Example:

```python
("Aarav Sharma", "Laptop", 899.99, "Electronics")
```

The full list of 26 orders is documented in `main.py`.

---

## Data Structures Used

| Structure | Purpose |
|---|---|
| **List** | Stores customer names and the order tuples |
| **Tuple** | Stores one order as an immutable record |
| **Dictionary** | Maps customers to products, products to categories, and aggregates totals |
| **Set** | Stores unique products, unique categories, and customer groups |
| **List comprehension** | Identifies customers who purchased electronics |
| **Nested dictionary/set** | Maps categories to the set of customers who bought from them |

### Customer product dictionary

The program builds:

```python
{
    "Aarav Sharma": ["Laptop", "Python Guide", "Coffee Maker"],
    ...
}
```

Dictionary methods used:

- `update()` to add customer records
- `setdefault()` to create missing records and modify product lists
- `get()` to retrieve customer product lists safely

---

## Analysis Performed

### 1. Customer spending

Spending is calculated with a loop over the order tuples. Each order contributes
its price exactly once.

Classification rules:

| Total spending | Classification |
|---|---|
| Above $100 | High-value buyer |
| $50 through $100 inclusive | Moderate buyer |
| Below $50 | Low-value buyer |

### 2. Category revenue

Revenue is summed once per order using the order list. The customer product
dictionary is **not** used for revenue calculations, which avoids
double-counting.

### 3. Unique items

- Unique products are extracted with a set.
- Unique categories are extracted from the product-to-category dictionary.

### 4. Rankings

- Top three customers are sorted by spending (descending), then by name
  alphabetically for ties.
- Product frequency is sorted by count (descending), then by product name
  alphabetically for ties.

### 5. Cross-category analysis

- Customers are grouped by category using sets.
- Customers buying from two or more categories are identified.
- Set intersection finds customers who bought both electronics and clothing.

---

## Key Results

### Customer classification

| Classification | Customers |
|---|---|
| High-value buyer | 7 |
| Moderate buyer | 2 |
| Low-value buyer | 1 |

Top three customers:

1. Aarav Sharma — $1,018.98
2. Chen Wei — $779.49
3. Ethan Miller — $278.24

### Revenue by category

| Category | Orders | Revenue | Share |
|---|---:|---:|---:|
| Electronics | 6 | $2,058.46 | 70.0% |
| Clothing | 8 | $438.86 | 14.9% |
| Books | 4 | $168.98 | 5.7% |
| Home | 3 | $167.75 | 5.7% |
| Sports | 5 | $104.95 | 3.6% |
| **Total** | **26** | **$2,939.00** | **100%** |

### Cross-category findings

- 5 customers purchased electronics.
- 8 customers purchased from two or more categories.
- 2 customers purchased both electronics and clothing: Ethan Miller and
  Hana Sato.
- Water Bottle is the most frequently purchased product (3 orders), but it has
  a low price and therefore does not dominate revenue.

---

## Business Insights

1. Electronics is the highest-revenue category, contributing 70.0% of total
   revenue. The business is highly dependent on this category.
2. High-value buyers generate 93.1% of revenue, so retaining them is important.
3. The top three customers contribute 70.7% of revenue, indicating concentration
   in a small customer group.
4. Most customers already buy from multiple categories, which supports
   category-based loyalty offers.
5. Only 2 of 5 electronics buyers also bought clothing, suggesting an
   opportunity for targeted cross-selling.

---

## Practical Recommendations

1. Offer retention benefits to high-value and top-spending customers.
2. Bundle low-priced, frequently purchased items such as Water Bottle with
   higher-value products to increase average order value.
3. Promote clothing products specifically to electronics buyers.
4. Encourage multi-category baskets through loyalty rewards.
5. Collect product cost data before making any profit or margin claims.

---

## Limitations

- The dataset is fictional and small (10 customers, 26 orders), so results
  should not be generalized to a real business.
- The dataset has no dates, so time-based trends cannot be analyzed.
- The dataset has no product cost data, so revenue is reported instead of
  profit.
- No discounts, returns, refunds, taxes, or shipping charges are modeled.
- The project is descriptive; it does not prove cause-and-effect relationships.

---

## Verification

The program includes self-checks that confirm:

- Revenue from the order list, customer totals, and category totals match.
- Classification boundaries behave correctly at $50.00 and $100.00.
- Every customer has a spending record.

The calculations were also independently verified against expected values
before the final report was generated.

Run the program to see the verification message:

```text
Self-checks passed: revenue totals match and spending boundaries are correct.
```

---

## Learning Outcomes

After completing this project, a student can:

- Represent real-world records with lists, tuples, and dictionaries.
- Aggregate data with loops and conditionals.
- Use sets for uniqueness and membership analysis.
- Apply list comprehensions and deterministic sorting.
- Communicate data findings with evidence-based business insights.
- Distinguish revenue from profit and state analytical limitations clearly.
