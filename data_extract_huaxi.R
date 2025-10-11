# rm(list=ls());gc()

library(data.table)
library(dplyr)
library(magrittr)
library(mice)
library(parallel)
library(lubridate)
library(RPostgreSQL)
library(stringr)
library(readxl)

source("./EMR_LIP.R")

# ds_huaxi <- fread("/home/luojiawei/pengxiran_project_data/data_other_site/华西数据/终版数据集/华西_所有静态数据_终版_.csv")
# ds_huaxi[1:2,]


# rename_list <- list(
#     # 基本信息
#     "op_id" = "op_id",
#     "age" = "age",
#     "sex" = "sex",
#     "height" = "height",
#     "weight" = "weight",
#     "bmi" = "bmi",
#     "asa" = "asa",
#     "emop" = "emop",
#     "surgery_site" = "surgery_site",
    
#     # 时间相关
#     "opstart_time" = "opstart_time",
#     "opend_time" = "opend_time",
#     "anstart_time" = "anstart_time",
#     "anend_time" = "anend_time",
    
#     # 持续时间
#     "op_duration" = "op_duration",
#     "an_duration" = "an_duration",
    
#     # 术前疾病史
#     "preop_essential_hypertension" = "Essential_primary_hypertension",
#     "preop_coronary_heart_disease" = "Coronary_heart_disease",
#     "preop_congestive_heart_failure" = "Congestive_heart_failure",
#     "preop_atrial_fibrillation_and_flutter" = "Atrial_fibrillation_and_flutter",
#     "preop_abnormalities_of_heart_beat" = "Abnormalities_of_heart_beat",
#     "preop_diabetes_mellitus" = "Diabetes_mellitus",
#     "preop_cerebral_infarction" = "Cerebral_infarction",
#     "preop_transient_cerebral_ischemic_attacks" = "Transient_cerebral_ischemic_attacks_and_related_syndromes",
#     "preop_emphysema_or_copd" = "Emphysema_or_chronic_obstructive_pulmonary_disease",
#     "preop_asthma" = "Asthma",
#     "preop_acute_upper_respiratory_infections" = "Acute_upper_respiratory_infections",
#     "preop_abnormalities_of_breathing" = "Abnormalities_of_breathing",
#     "preop_chronic_kidney_disease" = "Chronic_kidney_disease_CKD",
#     "preop_chronic_viral_hepatitis" = "Chronic_viral_hepatitis",
#     "preop_liver_disease" = "Liver_disease",
#     "preop_gastro_esophageal_reflux_disease" = "Gastroesophageal_reflux_disease",
#     "preop_anemia" = "Anemia",
#     "preop_disorder_of_thyroid" = "Disorder_of_thyroid",
#     "preop_crrt" = "Pre_CRRT",
    
#     # 术后并发症
#     "postop_atelectasis" = "Atelectasis",
#     "postop_unplanned_intubation" = "Unplanned_tracheal_intubation",
#     "postop_pulmonary_infection" = "Pulmonary_infection",
#     "postop_pneumothorax" = "Pneumothorax",
#     "postop_respiratory_failure" = "Respiratory_failure",
#     "postop_respiratory_distress_syndrome" = "ARDS",
#     "postop_pulmonary_edema" = "Pulmonary_edema",
#     "postop_pleural_effusion" = "Pleural_effusion",
#     "postop_lung_complications" = "Postoperative_pulmonary_complications",
#     "postop_cardiac_complications" = "Cardiac_complications",
#     "postop_stroke" = "Stroke",
#     "postop_maces" = "MACEs",
#     "have_aki" = "Acute_kidney_injury",
#     "have_ali" = "Acute_liver_injury",
#     "postop_lung_complications" = "Postoperative_pulmonary_complications",
#     "death_30d" = "Inhospital_mortality",
    
#     # 其他
#     "have_icu" = "ICU_stay",
#     "icu_duration" = "Length_of_ICU_stay_hours",
#     "postop_continuous_renal_replacement_therapy" = "CRRT",
#     "postop_ventilation" = "Mechanical_ventilation"
# )

# # 重命名代码
# ds_huaxi_renamed <- ds_huaxi %>%
#     rename(!!!rename_list)
# ds_huaxi <- ds_huaxi_renamed

# ds_huaxi$preop_acute_respiratory_infections <- ds_huaxi$preop_acute_upper_respiratory_infections | ds_huaxi$preop_acute_lower_respiratory_infections
# ds_huaxi[1:2,]

# which(ds_huaxi$op_id == "" | is.na(ds_huaxi$op_id))
# fwrite(ds_huaxi, file = "/data/MOE_project_data/ds_huaxi.csv", row.names = FALSE)
ds_huaxi <- fread("/data/MOE_project_data/ds_huaxi.csv")

d_lab <- read_excel("./var_dict.xlsx", sheet=1, col_names = T)
d_vit <- read_excel("./var_dict.xlsx", sheet=2, col_names = T)
d_static <- read_excel("./var_dict.xlsx", sheet=3, col_names = T)


# labs <- fread("/home/luojiawei/yingchao_projects/PM_RAT_lung_data/华西_实验室数据_处理后.csv")
# labs <- labs[which(labs$op_id %in% ds_huaxi$op_id),]

# labs[1:2,]
# unique(labs$item_name)

# setdiff(names(ds_huaxi),d_static$itemid)
# setdiff(d_static$itemid, names(ds_huaxi))


# # 对labs按op_id进行排序
# setorder(labs, op_id)

# # 为labs创建索引，标记每个op_id的起始行和结束行
# labs_index <- labs[, .(start = .I[1], end = .I[.N]), by = op_id]
# setkey(labs_index, op_id)

# # 初始化 preop_labs（如果需要的话）
# preop_labs <- data.frame(
#     op_id = character(),
#     item_name = character(),
#     time1 = character(),  # 或者 POSIXct，取决于你的需求
#     time2 = character(),  # 或者 POSIXct，取决于你的需求
#     value = numeric(),
#     stringsAsFactors = FALSE
# )

# ds_huaxi[1:2,]
# labs[1:2,]

# # 遍历operations中的每一行
# for (i in 1:nrow(ds_huaxi)) {
# #   i <- 4
#   # 获取当前行的op_id和subject_id
#   cur_op_id <- ds_huaxi$op_id[i]
  
#   # 检查subject_id是否为NA
#   if (is.na(cur_op_id)) {
#     next  # 如果subject_id为NA，跳过此次循环
#   }
  
#   # 检查orin_time是否为NA
#   if (is.na(ds_huaxi$opstart_time[i])) {
#     next  # 如果orin_time为NA，跳过此次循环
#   }
  
#   # 计算时间阈值：max(admission_time, orin_time - 7*24*60)
#   time_threshold <- ds_huaxi$opstart_time[i] - days(7)
  
#   # 使用索引查找对应subject_id的labs记录
#   labs_rows <- labs_index[op_id == cur_op_id]
  
#   # 检查labs_rows是否包含NA值
#   if (nrow(labs_rows) == 0 || any(is.na(labs_rows$start)) || any(is.na(labs_rows$end))) {
#     next  # 如果索引包含NA值，跳过此次循环
#   }
  
#   # 获取该op_id的所有labs记录
#   patient_labs <- labs[labs_rows$start:labs_rows$end]
  
#   # 检查并删除time1为NA的记录
#   patient_labs <- patient_labs[!is.na(time1)]
  
#   if (nrow(patient_labs) > 0) {
#     # 筛选满足时间条件的labs记录：t > time_threshold 且 t < orin_time
#     valid_labs <- patient_labs[time1 > time_threshold & time1 < ds_huaxi$opstart_time[i]]
    
#     if (nrow(valid_labs) > 0) {
#       # 对于每个item_name，选择最后一次测量（时间最接近手术时间的）
#       last_tests <- valid_labs[, .SD[which.max(time1)], by = item_name]
      
#       # 添加op_id
#       last_tests[, op_id := cur_op_id]
#       # 调整 last_tests 的列顺序
#       last_tests <- last_tests[, c("op_id", "item_name", "time1", "time2", "value")]
#       # 将结果添加到preop_labs
#       preop_labs <- rbind(preop_labs, last_tests)
#     }
#   }
  
#   # 每处理1000行输出进度
#   if (i %% 1000 == 0) {
#     cat("已处理", i, "行，共", nrow(ds_huaxi), "行\n")
#   }
# }

# # 调整列的顺序
# setcolorder(preop_labs, c("op_id", "item_name", "time1", "time2", "value"))

# preop_labs[1:3,]
# dim(preop_labs)

# 保存结果
# fwrite(preop_labs, file = "/data/MOE_project_data/preop_labs_huaxi.csv", row.names = FALSE)
preop_labs <- fread("/data/MOE_project_data/preop_labs_huaxi.csv")


vitals <- fread("/home/luojiawei/yingchao_projects/PM_RAT_lung_data/华西_术中数据_处理后.csv")
vitals <- vitals[which(vitals$op_id %in% ds_huaxi$op_id),]
vitals <- vitals[which(vitals$item_name %in% d_vit$itemid),]

vitals <- merge(vitals, ds_huaxi[,c("op_id","opstart_time","opend_time")], by = "op_id", all.x = T)
vitals[1:2,]
# Only keep records between operation start and end time
vitals <- vitals[time1 >= opstart_time & time1 <= opend_time]
vitals$value[vitals$value == Inf] <- NA  # 将 Inf 值替换为 NA
vitals <- vitals[!is.na(vitals$value), ]  # 删除 value 为 NA 的行

# 使用 remove_extreme_value_long 函数去除 vitals 中的极端值
vitals <- remove_extreme_value_long(
    df = vitals,                    # 长表格式的 vitals 数据
    itemid_list = d_vit$itemid,     # 变量ID列表
    type_list = d_vit$value_type,   # 变量类型列表
    itemid_col = "item_name",       # vitals 中变量名的列名
    value_col = "value",            # vitals 中数值的列名
    var_dict = d_vit,               # 变量字典，包含 low, high, valid_value 等列
    sep = "\\|"                     # 分隔符，用于分割 valid_value
)


ds_huaxi <- ds_huaxi %>%
  filter(!is.na(opstart_time) & !is.na(opend_time) & opend_time > opstart_time,
         age >= 18,
         op_duration > 15)

ds_huaxi <- ds_huaxi[which(ds_huaxi$op_id %in% unique(vitals$op_id)),]


# First, get unique subject_id
unique_subjects <- unique(ds_huaxi$op_id)
n_subjects <- length(unique_subjects)

# Set a random seed to ensure reproducibility
set.seed(42)

# 随机打乱并分组
shuffled_subjects <- sample(unique_subjects)
n1 <- floor(n_subjects * 0.7)  # 训练集
n2 <- floor(n_subjects * 0.2)  # 测试集
n3 <- n_subjects - n1 - n2     # 验证集

# 分配数据集标签
ds_huaxi[, dataset := 0]
ds_huaxi[op_id %in% shuffled_subjects[1:n1], dataset := 1]                      # 训练集
ds_huaxi[op_id %in% shuffled_subjects[(n1+1):(n1+n2)], dataset := 2]           # 测试集  
ds_huaxi[op_id %in% shuffled_subjects[(n1+n2+1):n_subjects], dataset := 3]     # 验证集

# 输出分组结果
cat("数据集分组结果:\n")
cat("训练集:", sum(ds_huaxi$dataset==1), "例 (", round(sum(ds_huaxi$dataset==1)/nrow(ds_huaxi)*100,1), "%)\n")
cat("测试集:", sum(ds_huaxi$dataset==2), "例 (", round(sum(ds_huaxi$dataset==2)/nrow(ds_huaxi)*100,1), "%)\n")
cat("验证集:", sum(ds_huaxi$dataset==3), "例 (", round(sum(ds_huaxi$dataset==3)/nrow(ds_huaxi)*100,1), "%)\n")

fwrite(ds_huaxi[,c("op_id","death_30d","have_icu","have_aki","have_ali","postop_lung_complications","postop_cardiac_complications","dataset")], file = "./ds_id_huaxi.csv", row.names = FALSE)

ds_huaxi <- as.data.frame(ds_huaxi)

# 自定义填补函数
custom_impute <- function(data, var_dict) {
  # 设置随机种子
  set.seed(123)
  
  for (i in 1:ncol(data)) {
    var_name <- colnames(data)[i]
    var_type <- var_dict$value_type[var_dict$itemid == var_name]
    var_values <- var_dict$valid_value[var_dict$itemid == var_name]
    
    # 检查是否有缺失值
    if (any(is.na(data[, i]))) {
      if (var_type == "num") {
        # 数值型变量：使用中位数填补
        median_val <- median(data[, i], na.rm = TRUE)
        data[is.na(data[, i]), i] <- median_val
        cat("变量", var_name, "使用中位数填补，中位数值:", median_val, "\n")
      } else {
        # 分类变量（bin, cat, ord）：从valid_value中随机选择
        if (!is.na(var_values) && var_values != "") {
          # 分割valid_value中的值
          valid_options <- strsplit(as.character(var_values), "\\|")[[1]]
          valid_options <- trimws(valid_options)  # 去除空格
          
          # 随机选择填补值
          random_values <- sample(valid_options, sum(is.na(data[, i])), replace = TRUE)
          data[is.na(data[, i]), i] <- random_values
          cat("变量", var_name, "使用随机选择填补，从", length(valid_options), "个选项中随机选择\n")
        } else {
          # 如果没有valid_value，使用众数填补
          mode_val <- names(sort(table(data[, i], useNA = "no"), decreasing = TRUE))[1]
          data[is.na(data[, i]), i] <- mode_val
          cat("变量", var_name, "使用众数填补，众数值:", mode_val, "\n")
        }
      }
    }
  }
  return(data)
}

# 对三个数据集分别进行填补
cat("开始填补训练集...\n")
ds_huaxi[ds_huaxi$dataset==1, d_static$itemid] <- custom_impute(ds_huaxi[ds_huaxi$dataset==1, d_static$itemid], d_static)

cat("开始填补测试集...\n")
ds_huaxi[ds_huaxi$dataset==2, d_static$itemid] <- custom_impute(ds_huaxi[ds_huaxi$dataset==2, d_static$itemid], d_static)

cat("开始填补验证集...\n")
ds_huaxi[ds_huaxi$dataset==3, d_static$itemid] <- custom_impute(ds_huaxi[ds_huaxi$dataset==3, d_static$itemid], d_static)


# stat_lab <- get_stat_long(preop_labs, 
#                           d_lab$itemid, 
#                           d_lab$value_type,
#                           "item_name",
#                           "value",
#                           d_lab$cont,
#                           d_lab)

# stat_vit <- get_stat_long(vitals, 
#                           d_vit$itemid, 
#                           d_vit$value_type,
#                           "item_name",
#                           "value",
#                           d_vit$cont,
#                           d_vit)

# stat_static <- get_stat_wide(ds_huaxi,
#                               d_static$itemid,
#                               d_static$value_type,
#                               d_static$cont,
#                               d_static,
#                               sep = "\\|")


# save_stats_to_json(stat_static, "stat_static_huaxi.json")
# save_stats_to_json(stat_vit, "stat_vit_huaxi.json")
# save_stats_to_json(stat_lab, "stat_lab_huaxi.json")

stat_static <- load_stats_from_json("stat_static_huaxi.json",d_static)
stat_vit <- load_stats_from_json("stat_vit_huaxi.json",d_vit)
stat_lab <- load_stats_from_json("stat_lab_huaxi.json",d_lab)


vitals <- vitals[order(vitals$op_id),]
preop_labs <- preop_labs[order(preop_labs$op_id),]
preop_labs[1:2,]

vitals_index <- data.table(
  op_id = as.character(unique(vitals$op_id)),
  start_idx = match(unique(vitals$op_id), vitals$op_id),
  end_idx = c(match(unique(vitals$op_id), vitals$op_id)[-1] - 1, nrow(vitals))
)
setkey(vitals_index, op_id)

labs_index <- data.table(
  op_id = as.character(unique(preop_labs$op_id)),
  start_idx = match(unique(preop_labs$op_id), preop_labs$op_id),
  end_idx = c(match(unique(preop_labs$op_id), preop_labs$op_id)[-1] - 1, nrow(preop_labs))
)
setkey(labs_index, op_id)

# which(ds_huaxi$op_id == "80811814119bcd3b62bc")
ds_huaxi <- as.data.table(ds_huaxi)
get_1opid_data <- function(k) {
#   k <- 530
  cur_opid <- as.character(ds_huaxi$op_id[k])

  # cur_opid <- "80811814119bcd3b62bc"
  operationsrow <- as.data.frame(ds_huaxi[which(ds_huaxi$op_id == cur_opid),])
  
  t_start <- operationsrow$opstart_time
  t_end <- operationsrow$opend_time

  vit_idx <- vitals_index[.(cur_opid), on = "op_id"]
  lab_idx <- labs_index[.(cur_opid), on = "op_id"]
  
  if(nrow(vit_idx) > 0 && !is.na(vit_idx$start_idx) && !is.na(vit_idx$end_idx)) {
    vit_k <- vitals[vit_idx$start_idx:vit_idx$end_idx, 2:5, drop=F]
  } else {
    # warning(sprintf("找不到vitals索引或索引为NA，cur_opid: %s", cur_opid))
    vit_k <- vitals[0, drop=F]
  }

  if(nrow(lab_idx) > 0 && !is.na(lab_idx$start_idx) && !is.na(lab_idx$end_idx)) {
    lab_k <- preop_labs[lab_idx$start_idx:lab_idx$end_idx,]
  } else {
    # warning(sprintf("找不到labs索引或索引为NA，cur_opid: %s", cur_opid))
    lab_k <- preop_labs[0,]
  }

  lab_k$time1 <- as.numeric(difftime(lab_k$time1, t_start, units = "mins"))
  t_lab <- c(0)
  lab_k1 <- resample_long(lab_k,
                              d_lab$itemid,
                              d_lab$value_type,
                              d_lab$agg_f,
                              t_lab,
                              "time1",
                              NULL,
                              "item_name",
                              "value",
                              7 * 24 * 60,
                              direction = "left",
                              keepNArow = F,
                              keep_first = T)
  lab_k1 <- lab_k1[,c(1,3:ncol(lab_k1)),drop=F]
  lab_raw <- lab_k1
  mask_lab <- get_mask(lab_k1, colnames(lab_k1)[2:ncol(lab_k1)], "time")
  deltamat <- get_deltamat(mask_lab, colnames(mask_lab)[2:ncol(mask_lab)], "time")
  lab_k1 <- fill(lab_k1, 2:ncol(lab_k1), get_type(stat_lab), d_lab$fill1, d_lab$fill2, stat_lab, 1)
  lab_k1[,2:ncol(lab_k1)] <- lab_k1[,2:ncol(lab_k1)] %>% lapply(., as.numeric)

  vit_k$time1 <- as.numeric(difftime(vit_k$time1, t_start, units = "mins"))
  vit_k <- vit_k[vit_k$time1 >= 0 & vit_k$time1 <= as.numeric(difftime(t_end, t_start, units = "mins")),]
  if (nrow(vit_k) == 0) {
    t_vit <- c(0, as.numeric(difftime(t_end, t_start, units = "mins")))
  } else {
    t_vit <- seq(0, as.numeric(difftime(t_end, t_start, units = "mins")), 5)
  }
  vit_k1 <- resample_long(vit_k,
                              d_vit$itemid,
                              d_vit$value_type,
                              d_vit$agg_f,
                              t_vit,
                              "time1",
                              NULL,
                              "item_name",
                              "value",
                              5,
                              direction = "both",
                              keepNArow = F,
                              keep_first = T)
  
  vit_k1 <- vit_k1[,c(1,3:ncol(vit_k1)),drop=F]
  vit_raw <- vit_k1
  vit_k1$nibp_sbp <- ifelse(is.na(vit_k1$nibp_sbp), vit_k1$art_sbp, vit_k1$nibp_sbp)
  vit_k1$nibp_dbp <- ifelse(is.na(vit_k1$nibp_dbp), vit_k1$art_dbp, vit_k1$nibp_dbp)
  vit_k1$art_mbp <- (vit_k1$art_sbp + 2 * vit_k1$art_dbp) / 3
  vit_k1$nibp_mbp <- (vit_k1$nibp_sbp + 2 * vit_k1$nibp_dbp) / 3
  mask_vit <- get_mask(vit_k1, colnames(vit_k1)[2:ncol(vit_k1)], "time")
  vit_k1 <- fill(vit_k1, 2:ncol(vit_k1), get_type(stat_vit), d_vit$fill1, d_vit$fill2, stat_vit, 1)
  vit_k1[,2:ncol(vit_k1)] <- vit_k1[,2:ncol(vit_k1)] %>% lapply(., as.numeric)

  if(nrow(vit_k1) == 1){
      vit_k1$dt <- c(0)
  } else{
      vit_k1$dt <- c(0, diff(vit_k1$time))
  }
  vit_k1$dt <- vit_k1$dt / 60

  x_s <- operationsrow[,d_static$itemid,drop=F] %>% as.data.frame()
  x_s[1, is.na(x_s[1, ])] <- 0
  x_s <- to_onehot(x_s, 1:ncol(x_s), NULL, get_type(stat_static), stat_static)
  
  names(operationsrow)
  index <- c("death_30d","have_icu","have_aki","have_ali","postop_lung_complications","postop_cardiac_complications")
  y_static <- operationsrow[,index]
  y_mask1 <- rbind(apply(y_static, 2, function(x) ifelse(is.na(x), 0, 1)))
  y_mask1 <- y_mask1 %>% convert_to_numeric_df()
  y_static <- rbind(apply(y_static, 2, function(x) ifelse(is.na(x), 0, x)))
  y_static <- y_static %>% convert_to_numeric_df()

  return(list(lab_k1, mask_lab, 
              vit_k1, mask_vit, 
              x_s, y_static, y_mask1,
              lab_raw, vit_raw))
}

datas <- get_1opid_data(591)
datas[[3]]

process_data <- function(k, root_path) {
    id_k<-ds_huaxi$op_id[k]
    folder_path<-file.path(root_path, id_k)
    create_dir(folder_path, F)
    
    datas <- get_1opid_data(k)

    fwrite(datas[[1]], file=file.path(folder_path, "lab.csv"), row.names=F)
    fwrite(datas[[2]], file=file.path(folder_path, "mask_lab.csv"), row.names=F)

    fwrite(datas[[3]], file=file.path(folder_path, "vit.csv"), row.names=F)
    fwrite(datas[[4]], file=file.path(folder_path, "mask_vit.csv"), row.names=F)

    fwrite(datas[[5]], file=file.path(folder_path, "x_s.csv"), row.names=F)
    fwrite(datas[[6]], file=file.path(folder_path, "y_static.csv"), row.names=F)
    fwrite(datas[[7]], file=file.path(folder_path, "y_mask1.csv"), row.names=F)

    fwrite(datas[[8]], file=file.path(folder_path, "lab_raw.csv"), row.names=F)
    fwrite(datas[[9]], file=file.path(folder_path, "vit_raw.csv"), row.names=F)
}


root_path <- "/data/MOE_project_data/huaxi"
create_dir(root_path, T)

chunk_size <- 3000
num_rows <- nrow(ds_huaxi)
num_chunks <- ceiling(num_rows / chunk_size)

results <- list()

for (i in 1:num_chunks) {
  start_index <- (i - 1) * chunk_size + 1
  end_index <- min(i * chunk_size, num_rows)
  
  results[[i]] <- mclapply(start_index:end_index, 
                    function(x) {
                      result <- tryCatch({
                        process_data(x, root_path = root_path)
                      }, error = function(e) {
                        print(e)
                        print(x)
                      })
                      if(x %% 1000 == 0) print(x)
                      
                      return(result)
                    }, mc.cores = min(4, detectCores() - 1))
  gc()
}


cat("finish data generation\n")


# ================================

ds_huaxi <- as.data.table(ds_huaxi)
get_1opid_data <- function(k) {
#   k <- 530
  cur_opid <- as.character(ds_huaxi$op_id[k])

  # cur_opid <- "80811814119bcd3b62bc"
  operationsrow <- as.data.frame(ds_huaxi[which(ds_huaxi$op_id == cur_opid),])
  
  t_start <- operationsrow$opstart_time
  t_end <- operationsrow$opend_time

  vit_idx <- vitals_index[.(cur_opid), on = "op_id"]
  
  
  if(nrow(vit_idx) > 0 && !is.na(vit_idx$start_idx) && !is.na(vit_idx$end_idx)) {
    vit_k <- vitals[vit_idx$start_idx:vit_idx$end_idx, 2:5, drop=F]
  } else {
    # warning(sprintf("找不到vitals索引或索引为NA，cur_opid: %s", cur_opid))
    vit_k <- vitals[0, drop=F]
  }

  vit_k$time1 <- as.numeric(difftime(vit_k$time1, t_start, units = "mins"))
  vit_k <- vit_k[vit_k$time1 >= 0 & vit_k$time1 <= as.numeric(difftime(t_end, t_start, units = "mins")),]
  if (nrow(vit_k) == 0) {
    t_vit <- c(0, as.numeric(difftime(t_end, t_start, units = "mins")))
  } else {
    t_vit <- seq(0, as.numeric(difftime(t_end, t_start, units = "mins")), 5)
  }
  vit_k1 <- resample_long(vit_k,
                              d_vit$itemid,
                              d_vit$value_type,
                              d_vit$agg_f,
                              t_vit,
                              "time1",
                              NULL,
                              "item_name",
                              "value",
                              5,
                              direction = "both",
                              keepNArow = T,
                              keep_first = T)
  
  vit_k1 <- vit_k1[,c(1,3:ncol(vit_k1)),drop=F]
  vit_raw <- vit_k1


  return(list(vit_raw))
}

datas <- get_1opid_data(591)
datas[[1]]

process_data <- function(k, root_path) {
    id_k<-ds_huaxi$op_id[k]
    folder_path<-file.path(root_path, id_k)

    datas <- get_1opid_data(k)

    fwrite(datas[[1]], file=file.path(folder_path, "vit_raw_full.csv"), row.names=F)
}


root_path <- "/data/MOE_project_data/huaxi"


chunk_size <- 3000
num_rows <- nrow(ds_huaxi)
num_chunks <- ceiling(num_rows / chunk_size)

results <- list()

for (i in 1:num_chunks) {
  start_index <- (i - 1) * chunk_size + 1
  end_index <- min(i * chunk_size, num_rows)
  
  results[[i]] <- mclapply(start_index:end_index, 
                    function(x) {
                      result <- tryCatch({
                        process_data(x, root_path = root_path)
                      }, error = function(e) {
                        print(e)
                        print(x)
                      })
                      if(x %% 1000 == 0) print(x)
                      
                      return(result)
                    }, mc.cores = min(4, detectCores() - 1))
  gc()
}


cat("finish data generation\n")


