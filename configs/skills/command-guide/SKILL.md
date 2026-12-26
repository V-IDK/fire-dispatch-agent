---
name: command-guide
description: 消防指挥与接处警多源问答操作指南（纯 Python + SQLite 沙盒标准版）。覆盖当前警情概况、上游接警核实与原话、出动力量、周边资源、执勤战备、警情趋势与预案规范。
phase: guide
---

# 消防指挥问答操作指南

本指南按「## 章节」与「### 问 N」组织，每条 SQL 均由系统自动标注 `-- sqlId: <编号>`，调用 `execute_sql` 时优先传 `sql_id` 而非手写 SQL。

1. 只允许单条只读 `SELECT` / `WITH ... SELECT` 查询（`sqlglot` AST 强校验）。
2. 当前警情上下文参数为 `@incident_id`；涉及现场态势、最新反馈或警情概况时调用 `get_incident_situation_timeline` 与 `get_upstream_incident_context` 按统一时间线自动融合全部来电通话（含未封板视图）、现场正式反馈与未撤回群消息。
3. 未提及或 `NULL` 的被困/伤亡数字严禁补写为 `0`。
4. 数据存在「类别维度 + 数值指标」关系时调用 `submit_charts` 输出柱状图/折线图/饼图。

---

## 通用SQL：警情定位与公共数据

### SQL1：最近 5 起警情（无当前警情 ID 时列出供选择）

```sql
SELECT incident_id AS 警情ID, alarm_number AS 警情编号, incident_name AS 警情名称,
       district AS 行政区, address AS 事发地址, category_name AS 警情类型,
       alarm_level AS 警情等级, status AS 当前状态, alarm_time AS 接警时间
FROM incidents
ORDER BY alarm_time DESC, incident_id DESC
LIMIT 5;
```

### 公共块A：警情基本信息

```sql
SELECT incident_id AS 警情ID, alarm_number AS 警情编号, incident_name AS 警情名称,
       district AS 行政区, address AS 事发地址, category_code AS 类型代码,
       category_name AS 警情类型, alarm_level AS 警情等级, status AS 当前状态,
       summary AS 警情概况, alarm_time AS 接警时间, dispatch_time AS 调派时间,
       arrival_time AS 到场时间, controlled_time AS 控制时间, commander AS 现场指挥员
FROM incidents
WHERE incident_id = @incident_id;
```

### 公共块B：出动力量与车辆明细

```sql
SELECT dispatch_id AS 处警ID, station_name AS 出动消防站, vehicle_plate AS 车牌号,
       vehicle_type AS 车型, personnel_count AS 出动人数, commander AS 带队干部,
       dispatched_at AS 出动时间, arrived_at AS 到场时间, unit_status AS 车辆状态
FROM dispatched_units
WHERE incident_id = @incident_id
ORDER BY dispatched_at ASC, dispatch_id ASC;
```

### 公共块C：现场反馈与人员核查记录

```sql
SELECT update_id AS 反馈ID, reported_at AS 反馈时间, reporter_name AS 反馈人,
       reporter_unit AS 反馈单位, update_type AS 类型,
       trapped_count AS 核实被困人数, rescued_count AS 救出人数, evacuated_count AS 疏散人数,
       civilian_injured_count AS 群众受伤人数, civilian_dead_count AS 群众死亡人数,
       team_injured_count AS 队伍受伤人数, team_dead_count AS 队伍死亡人数,
       fire_status AS 火势状态, burning_material AS 燃烧物质,
       burning_area_sqm AS 燃烧面积平方米, notes AS 现场说明
FROM field_updates
WHERE incident_id = @incident_id
ORDER BY reported_at DESC, update_id DESC;
```

---

## 快速掌握：当前警情概况与核实

### 问 1：当前这起警情是什么情况？
典型问法：这起警情现在什么情况／当前警情概况如何／现场最新进展是什么／现场现在处于什么阶段

回答要点：调用 `get_incident_situation_timeline` 融合全部上游接警通话视图（含多通来电及未封板视图）、公共块A/B/C以及群消息，按时间线并标明信源核实级别（caller_unverified / group_live / field_confirmed）概括时间、地址、现象、人员状态、已调力量与现场最新进展。

```sql
SELECT i.incident_id AS 警情ID, i.incident_name AS 警情名称, i.address AS 事发地址,
       i.category_name AS 警情类型, i.alarm_level AS 警情等级, i.status AS 当前状态,
       i.alarm_time AS 接警时间, i.arrival_time AS 到场时间, i.commander AS 现场指挥员,
       i.summary AS 警情概况
FROM incidents i
WHERE i.incident_id = @incident_id;
```

### 问 2：被困人数核实了吗？报警人原话怎么说？
典型问法：有人被困吗／人员伤亡核实了吗／报警人是怎么说的／通话原文怎么说／还有哪些待核实项

回答要点：必须调用 `get_upstream_incident_context` 读取上游 3 栏准入视图、精确字符级原话引文和《重点待核》清单，并对照 `field_updates` 现场反馈与群消息说明最新核查状态。

```sql
SELECT reported_at AS 反馈时间, reporter_name AS 反馈人, reporter_unit AS 反馈单位,
       trapped_count AS 现场核实被困人数, rescued_count AS 救出人数,
       evacuated_count AS 疏散人数, civilian_injured_count AS 群众受伤人数,
       notes AS 现场说明
FROM field_updates
WHERE incident_id = @incident_id
ORDER BY reported_at DESC;
```

---

## 力量研判：出动与到场力量评估

### 问 3：目前已调派和到场了哪些消防力量？
典型问法：派了多少车和人／出动力量够不够／哪些站已经到场／现场指挥员是谁

```sql
SELECT station_name AS 消防站,
       COUNT(*) AS 车辆数,
       SUM(personnel_count) AS 出动人数,
       SUM(CASE WHEN unit_status = '已到场' THEN 1 ELSE 0 END) AS 已到场车数,
       MAX(commander) AS 带队干部
FROM dispatched_units
WHERE incident_id = @incident_id
GROUP BY station_name
ORDER BY 车辆数 DESC, station_name ASC;
```

---

## 周边资源：消火栓水源与消防站

### 问 4：周边500米有哪些消火栓和水源？
典型问法：附近消火栓分布／周围水源情况／附近有哪些可用市政消火栓

```sql
SELECT h.hydrant_code AS 消火栓编号, h.address AS 位置, h.hydrant_type AS 类型,
       h.pressure_mpa AS 水压MPa, h.status AS 状态,
       ROUND(
           SQRT(
               ((h.lat - i.lat) * 111000.0) * ((h.lat - i.lat) * 111000.0) +
               ((h.lon - i.lon) * 95000.0) * ((h.lon - i.lon) * 95000.0)
           ),
           0
       ) AS 估算距离米
FROM hydrants h
JOIN incidents i ON i.incident_id = @incident_id
WHERE i.lat IS NOT NULL
  AND i.lon IS NOT NULL
  AND (
    ((h.lat - i.lat) * 111000.0) * ((h.lat - i.lat) * 111000.0) +
    ((h.lon - i.lon) * 95000.0) * ((h.lon - i.lon) * 95000.0)
) <= 500.0 * 500.0
ORDER BY 估算距离米 ASC;
```

### 问 5：周边有哪些消防站和重点单位？
典型问法：附近最近的消防站／周边消防救援站／周边有哪些重点单位

```sql
SELECT s.station_name AS 消防站名称, s.station_type AS 站点类型, s.district AS 行政区,
       s.on_duty_personnel AS 在位人数, s.available_vehicles AS 可用车辆数,
       s.aerial_trucks AS 举高车, s.foam_trucks AS 泡沫车,
       ROUND(
           SQRT(
               ((s.lat - i.lat) * 111000.0) * ((s.lat - i.lat) * 111000.0) +
               ((s.lon - i.lon) * 95000.0) * ((s.lon - i.lon) * 95000.0)
           ),
           0
       ) AS 估算距离米
FROM fire_stations s
JOIN incidents i ON i.incident_id = @incident_id
WHERE i.lat IS NOT NULL
  AND i.lon IS NOT NULL
ORDER BY 估算距离米 ASC
LIMIT 5;
```

```sql
SELECT k.unit_name AS 重点单位名称, k.unit_category AS 单位类别, k.district AS 行政区,
       k.hazard_level AS 风险等级, k.building_floors AS 建筑层数,
       k.fire_safety_contact AS 责任人,
       ROUND(
           SQRT(
               ((k.lat - i.lat) * 111000.0) * ((k.lat - i.lat) * 111000.0) +
               ((k.lon - i.lon) * 95000.0) * ((k.lon - i.lon) * 95000.0)
           ),
           0
       ) AS 估算距离米
FROM key_units k
JOIN incidents i ON i.incident_id = @incident_id
WHERE i.lat IS NOT NULL
  AND i.lon IS NOT NULL
ORDER BY 估算距离米 ASC
LIMIT 5;
```

---

## 领导报送：初报底稿与现场综合汇报

### 问 6：生成当前警情的综合汇报或初报
典型问法：帮我写一份警情汇报／查看初报底稿／整理当前警情首报续报

回答要点：结合 `get_upstream_incident_context` 中的已核验初报底稿、公共块 A/B/C 及群消息生成综合汇报，缺失字段如实写“待核实”。

```sql
SELECT report_id AS 报告ID, template_id AS 模板, category_name AS 警情类别,
       district AS 行政区, handoff_status AS 核查状态, created_at AS 生成时间
FROM incident_reports
WHERE incident_id = @incident_id
ORDER BY created_at DESC
LIMIT 3;
```

---

## 执勤战备：队站人员在位与车辆装备

### 问 7：哪些消防站人员在位不足？
典型问法：各消防站在位率统计／人员在位情况／哪些队站在位人数不达标

```sql
SELECT station_name AS 消防站名称, district AS 行政区, station_type AS 站点类型,
       authorized_personnel AS 应到人数, on_duty_personnel AS 在位人数,
       ROUND(on_duty_personnel * 100.0 / NULLIF(authorized_personnel, 0), 1) AS 在位率百分比,
       available_vehicles AS 可用车辆, maintenance_vehicles AS 维修停驶车辆
FROM fire_stations
ORDER BY 在位率百分比 ASC, station_name ASC;
```

### 问 8：各站特种车辆（举高车/泡沫车/大流量供水车）配备情况如何？
典型问法：全市举高车分布／泡沫车和大流量供水车有哪些站／特种车辆统计

```sql
SELECT district AS 行政区,
       SUM(aerial_trucks) AS 举高车数,
       SUM(foam_trucks) AS 泡沫车数,
       SUM(high_flow_water_trucks) AS 大流量供水车数,
       SUM(available_vehicles) AS 总可用车辆数,
       SUM(maintenance_vehicles) AS 维修停驶车数
FROM fire_stations
GROUP BY district
ORDER BY 总可用车辆数 DESC, district ASC;
```

---

## 重点单位监管：高风险场所与熟悉演练

### 问 9：重点单位风险分布和最近熟悉演练情况如何？
典型问法：重点单位清单／高风险重点单位有哪些／重点单位分布统计

```sql
SELECT unit_name AS 单位名称, district AS 行政区, unit_category AS 单位类别,
       hazard_level AS 风险等级, building_floors AS 建筑层数,
       last_drill_date AS 最近熟悉演练日期
FROM key_units
ORDER BY CASE hazard_level WHEN '高' THEN 1 WHEN '中' THEN 2 ELSE 3 END, last_drill_date ASC;
```

---

## 警情统计与趋势：月度环比与增长分析

### 问 10：近期哪个区域警情增长最快？
典型问法：本月对比上月哪个区警情增长最多／警情涨幅排名／近期警情趋势分析

```sql
WITH recent_months AS (
    SELECT DISTINCT year * 100 + month AS ym
    FROM fire_stats
    ORDER BY ym DESC
    LIMIT 2
),
bounds AS (
    SELECT MAX(ym) AS cur_ym, MIN(ym) AS prev_ym
    FROM recent_months
)
SELECT f.district AS 行政区,
       SUM(
           CASE
               WHEN b.prev_ym < b.cur_ym AND (f.year * 100 + f.month) = b.prev_ym
               THEN f.incident_count ELSE 0
           END
       ) AS 上月起数,
       SUM(
           CASE
               WHEN (f.year * 100 + f.month) = b.cur_ym
               THEN f.incident_count ELSE 0
           END
       ) AS 本月起数,
       SUM(
           CASE
               WHEN (f.year * 100 + f.month) = b.cur_ym
               THEN f.incident_count ELSE 0
           END
       ) - SUM(
           CASE
               WHEN b.prev_ym < b.cur_ym AND (f.year * 100 + f.month) = b.prev_ym
               THEN f.incident_count ELSE 0
           END
       ) AS 净增起数
FROM fire_stats f
CROSS JOIN bounds b
WHERE (f.year * 100 + f.month) IN (b.prev_ym, b.cur_ym)
GROUP BY f.district
ORDER BY 净增起数 DESC, 本月起数 DESC;
```

---

## 预案规范与处置建议

### 问 11：消防应急响应分几级？高层火灾或危化品泄漏如何处置？
典型问法：应急响应等级怎么划分／高层建筑火灾处置要点／危险化学品泄漏怎么处置／电动自行车火灾注意事项

回答要点：属于制度/预案类文档问答，调用 `retrieve_knowledge` 获取 `SOP` 规范卡片直接作答，并在末尾标注依据文档标题，不查数据库。
