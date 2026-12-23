WITH customers AS (
    SELECT DISTINCT customer_id FROM orders
    WHERE ordered_on >= $as_of - 90 AND ordered_on < $as_of
),
recent AS (
    SELECT * FROM orders
    WHERE ordered_on >= $since AND ordered_on < $as_of
)
