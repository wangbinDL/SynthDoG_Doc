-- Run read-only against recipes_v1/PLAN.sqlite. The C checkpoint used arm=2;
-- repeat=0 excludes artificial batch padding. A crop belongs to its parent page.
--
-- 1. Check that every Markdown input page has exactly one layout and the same image.
WITH layouts AS (
    SELECT parent_page, count(*) AS n, min(image_sha) AS image_sha
    FROM records WHERE family = 'elements' AND element = 'layout' GROUP BY parent_page
)
SELECT count(*) AS markdown_pages, count(DISTINCT m.record_id) AS unique_markdown_pages,
       sum(CASE WHEN l.n = 1 AND l.image_sha = m.image_sha THEN 1 ELSE 0 END) AS matching_layouts
FROM records AS m LEFT JOIN layouts AS l ON l.parent_page = m.record_id
WHERE m.family = 'synthetic' AND m.element = 'markdown';

-- 2. Both labels can be over the training target-length limit on the same page.
SELECT m.status AS markdown_status, l.status AS layout_status, count(*) AS excluded_pages
FROM records AS m JOIN records AS l ON l.family = 'elements' AND l.element = 'layout'
                                    AND l.parent_page = m.record_id
LEFT JOIN common_pages AS c ON c.record_id = m.record_id
WHERE m.family = 'synthetic' AND m.element = 'markdown' AND c.record_id IS NULL
GROUP BY m.status, l.status ORDER BY m.status, l.status;

-- 3. Start with every common page: an inner join would silently lose pages with no final crop.
WITH by_parent AS (
    SELECT r.parent_page, sum(r.element = 'layout') AS layouts,
           sum(r.element = 'text') AS texts, sum(r.element = 'formula') AS formulas,
           sum(r.element = 'table') AS tables
    FROM plan AS p JOIN records AS r ON r.id = p.rid
    WHERE p.arm = 2 AND p.repeat = 0 AND r.family = 'elements'
    GROUP BY r.parent_page
)
SELECT (coalesce(b.texts, 0) > 0) AS has_text, (coalesce(b.formulas, 0) > 0) AS has_formula,
       (coalesce(b.tables, 0) > 0) AS has_table, count(*) AS pages,
       sum(coalesce(b.layouts, 0) = 1) AS pages_with_one_layout,
       sum(coalesce(b.texts, 0)) AS text_crops, sum(coalesce(b.formulas, 0)) AS formula_crops,
       sum(coalesce(b.tables, 0)) AS table_crops
FROM common_pages AS c LEFT JOIN by_parent AS b ON b.parent_page = c.record_id
GROUP BY 1, 2, 3 ORDER BY 1, 2, 3;

-- 4. Reconcile crops emitted by the builder with non-padding C training examples.
-- Each raw crop is counted once. The priority in CASE makes the reasons disjoint.
SELECT r.element, CASE
       WHEN p.rid IS NOT NULL THEN 'in_C'
       WHEN r.status <> 'ok' THEN 'audit:' || r.status
       WHEN c.record_id IS NULL THEN 'parent_not_in_common_pages'
       WHEN EXISTS (SELECT 1 FROM image_conflicts AS ic
                    WHERE ic.family = r.family AND ic.element = r.element AND ic.image_sha = r.image_sha)
         THEN 'conflicting_targets_for_image'
       WHEN EXISTS (SELECT 1 FROM records AS kept JOIN candidates AS k ON k.id = kept.id
                    WHERE kept.family = r.family AND kept.element = r.element
                      AND kept.image_sha = r.image_sha AND kept.target_sha = r.target_sha
                      AND kept.id <> r.id)
         THEN 'duplicate_image_and_target'
       ELSE 'other' END AS disposition, count(*) AS crops
FROM records AS r LEFT JOIN common_pages AS c ON c.record_id = r.parent_page
LEFT JOIN plan AS p ON p.rid = r.id AND p.arm = 2 AND p.repeat = 0
WHERE r.family = 'elements' AND r.element IN ('text','formula','table')
GROUP BY 1, 2 ORDER BY 1, 2;
