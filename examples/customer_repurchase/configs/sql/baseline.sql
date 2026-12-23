SELECT customer_id,
       count(r.ordered_on) AS order_count,
       coalesce(sum(r.amount), 0) AS spend
FROM customers LEFT JOIN recent r USING (customer_id)
GROUP BY customer_id
ORDER BY customer_id
