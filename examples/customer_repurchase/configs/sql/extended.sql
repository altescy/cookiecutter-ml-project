SELECT customer_id,
       count(r.ordered_on) AS order_count,
       coalesce(sum(r.amount), 0) AS spend,
       count(DISTINCT r.ordered_on) AS active_days,
       coalesce(sum(r.units), 0) AS units,
       coalesce($as_of - max(r.ordered_on), 91) AS days_since_order
FROM customers LEFT JOIN recent r USING (customer_id)
GROUP BY customer_id
ORDER BY customer_id
