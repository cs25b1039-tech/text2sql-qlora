"""Generates two clean sample SQLite databases for the Streamlit demo."""

import sqlite3
from pathlib import Path

OUT_DIR = Path(__file__).parent


def create_ecommerce_db():
    db_path = OUT_DIR / "ecommerce.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT,
            city TEXT,
            signup_year INTEGER
        );
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT,
            category TEXT,
            price REAL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            product_id INTEGER,
            quantity INTEGER,
            total_amount REAL,
            status TEXT
        );

        INSERT INTO customers VALUES
            (1, 'Aarav Sharma', 'Bengaluru', 2023),
            (2, 'Priya Nair', 'Chennai', 2024),
            (3, 'Rohan Verma', 'Mumbai', 2022),
            (4, 'Sneha Iyer', 'Hyderabad', 2024),
            (5, 'Karthik Rao', 'Pune', 2023);

        INSERT INTO products VALUES
            (101, 'Mechanical Keyboard', 'Electronics', 4500.0),
            (102, 'USB-C Hub', 'Electronics', 1800.0),
            (103, 'Ergonomic Chair', 'Furniture', 14500.0),
            (104, 'Standing Desk Mat', 'Furniture', 2200.0),
            (105, 'Noise Cancelling Headphones', 'Audio', 9500.0);

        INSERT INTO orders VALUES
            (1001, 1, 101, 1, 4500.0, 'Delivered'),
            (1002, 1, 105, 1, 9500.0, 'Delivered'),
            (1003, 2, 103, 1, 14500.0, 'Delivered'),
            (1004, 3, 102, 2, 3600.0, 'Shipped'),
            (1005, 4, 104, 1, 2200.0, 'Pending'),
            (1006, 5, 103, 1, 14500.0, 'Delivered'),
            (1007, 2, 102, 3, 5400.0, 'Delivered'),
            (1008, 3, 105, 1, 9500.0, 'Cancelled');
        """
    )
    conn.commit()
    conn.close()


def create_company_hr_db():
    db_path = OUT_DIR / "company_hr.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE departments (
            dept_id INTEGER PRIMARY KEY,
            dept_name TEXT,
            location TEXT
        );
        CREATE TABLE employees (
            emp_id INTEGER PRIMARY KEY,
            name TEXT,
            role TEXT,
            dept_id INTEGER,
            salary INTEGER,
            years_exp INTEGER
        );

        INSERT INTO departments VALUES
            (1, 'Engineering', 'Bengaluru'),
            (2, 'Data Science', 'Hyderabad'),
            (3, 'Product', 'Mumbai'),
            (4, 'Sales', 'Delhi');

        INSERT INTO employees VALUES
            (1, 'Ananya Gupta', 'Senior ML Engineer', 2, 185000, 6),
            (2, 'Vikram Joshi', 'Backend Engineer', 1, 145000, 4),
            (3, 'Meera Krishnan', 'Staff Architect', 1, 240000, 9),
            (4, 'Rahul Menon', 'Data Analyst', 2, 95000, 2),
            (5, 'Divya Patel', 'Product Manager', 3, 165000, 5),
            (6, 'Arjun Reddy', 'Account Executive', 4, 110000, 3),
            (7, 'Neha Kapoor', 'AI Engineer', 2, 160000, 4);
        """
    )
    conn.commit()
    conn.close()


if __name__ == "__main__":
    create_ecommerce_db()
    create_company_hr_db()
    print("Created sample_data/ecommerce.sqlite and sample_data/company_hr.sqlite")