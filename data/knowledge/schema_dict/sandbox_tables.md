# 统一指挥沙盒数据库表字典（SCHEMA_DICT）

## SCHEMA_01 警情主表
表：警情主表 (incidents)
数据类型：sandbox
【字段列表】
- incident_id: 警情唯一ID（主键，串联上游接警准入与下游指挥问答）
- alarm_number: 警情编号
- incident_name: 警情名称
- address: 事发详细地址
- district: 所属行政区
- category_code: 警情类别代码（10000火灾扑救/20000抢险救援/50000社会救助等）
- category_name: 警情类别名称
- alarm_level: 警情等级（1-4）
- status: 当前警情状态（处置中/已控制/已结案等）
- summary: 警情概况
- alarm_time: 接警时间
- dispatch_time: 调派时间
- arrival_time: 到场时间
- controlled_time: 控制时间
- commander: 现场指挥员
- lat: 纬度
- lon: 经度

## SCHEMA_02 出动力量与车辆明细表
表：出动力量与车辆明细表 (dispatched_units)
数据类型：sandbox
【字段列表】
- dispatch_id: 处警记录ID
- incident_id: 关联警情ID
- station_id: 出动消防站ID
- station_name: 出动消防站名称
- vehicle_plate: 车辆号牌
- vehicle_type: 车型名称（水罐消防车/泡沫消防车/登高平台车/抢险救援车等）
- personnel_count: 出动指战员人数
- commander: 带队干部
- dispatched_at: 出动时间
- arrived_at: 到场时间
- unit_status: 车辆状态（途中/已到场/已归队）

## SCHEMA_03 现场反馈与文书表
表：现场反馈与文书表 (field_updates)
数据类型：sandbox
【字段列表】
- update_id: 现场反馈ID
- incident_id: 关联警情ID
- reported_at: 反馈时间
- reporter_name: 反馈人
- reporter_unit: 反馈单位
- update_type: 反馈类型（现场反馈/首报/续报/指挥文书）
- trapped_count: 现场核实被困人数（NULL表示未核实，不等于0）
- rescued_count: 救出人数
- evacuated_count: 疏散人数
- civilian_injured_count: 群众受伤人数
- civilian_dead_count: 群众死亡人数
- team_injured_count: 队伍受伤人数
- team_dead_count: 队伍死亡人数
- fire_status: 火势与烟雾状态
- burning_material: 燃烧物质
- burning_area_sqm: 燃烧面积（平方米）
- notes: 现场详细说明

## SCHEMA_04 消防救援站执勤战备表
表：消防救援站执勤战备表 (fire_stations)
数据类型：sandbox
【字段列表】
- station_id: 消防站ID
- station_name: 消防站名称
- district: 所属行政区
- station_type: 站点类型（特勤站/一级站/二级站/小型站）
- authorized_personnel: 编制应到人数
- on_duty_personnel: 当前在位人数
- available_vehicles: 执勤可用车辆数
- maintenance_vehicles: 维修停驶车辆数
- aerial_trucks: 举高车数
- foam_trucks: 泡沫车数
- high_flow_water_trucks: 大流量供水车数
- lat: 纬度
- lon: 经度

## SCHEMA_05 市政消火栓水源表
表：市政消火栓水源表 (hydrants)
数据类型：sandbox
【字段列表】
- hydrant_id: 消火栓ID
- hydrant_code: 消火栓编号
- district: 所属行政区
- address: 所在位置
- hydrant_type: 类型（地上式/地下式）
- pressure_mpa: 水压（MPa）
- status: 可用状态（正常/维修/停用）
- lat: 纬度
- lon: 经度

## SCHEMA_06 消防安全重点单位表
表：消防安全重点单位表 (key_units)
数据类型：sandbox
【字段列表】
- unit_id: 重点单位ID
- unit_name: 单位名称
- district: 所属行政区
- unit_category: 单位类别（商业综合体/医院/危化品仓储/高层住宅/物流园区等）
- address: 详细地址
- hazard_level: 风险等级（高/中/低）
- building_floors: 建筑层数
- fire_safety_contact: 消防安全责任人
- last_drill_date: 最近熟悉演练日期
- lat: 纬度
- lon: 经度

## SCHEMA_07 历史警情统计宽表
表：历史警情统计宽表 (fire_stats)
数据类型：sandbox
【字段列表】
- stat_id: 统计记录ID
- incident_date: 警情日期（YYYY-MM-DD）
- year: 年份
- month: 月份（1-12）
- hour_of_day: 报警小时（0-23）
- district: 行政区
- category_code: 警情类别代码
- category_name: 警情类别名称
- venue_type: 场所类型（住宅/商业/厂房仓储/交通工具/户外等）
- incident_count: 警情起数
- direct_loss_wanyuan: 直接财产损失（万元）
