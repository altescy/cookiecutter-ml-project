SELECT DISTINCT customer_id FROM orders
WHERE ordered_on >= $as_of AND ordered_on < $end
