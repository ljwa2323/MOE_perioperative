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

operations <- fread("/data/inspire_benchmark_data/operation_derived1.csv")
operations[1:3,]
names(operations)
operations$preop_acute_respiratory_infections <- ifelse(
  (operations$preop_acute_upper_respiratory_infections == 1 | operations$preop_acute_lower_respiratory_infections == 1), 
  1, 0
)

# 保留年龄大于18岁，麻醉方式为全麻，手术时长大于15分钟的样本
operations <- operations %>%
  filter(
    operations$age >= 18,
    operations$antype == "General", 
    operations$op_duration > 15
  )


d_lab <- read_excel("./var_dict.xlsx", sheet=1, col_names = T)
d_vit <- read_excel("./var_dict.xlsx", sheet=2, col_names = T)
d_static <- read_excel("./var_dict.xlsx", sheet=3, col_names = T)



labs <- fread("/home/luojiawei/pengxiran_project_data/inspire-a-publicly-available-research-dataset-for-perioperative-medicine-1.2/labs.csv")
labs <- labs[which(labs$subject_id %in% operations$subject_id),]
labs[1:3,]

# 对labs按subject_id进行排序
setorder(labs, subject_id)

# 为labs创建索引，标记每个subject_id的起始行和结束行
labs_index <- labs[, .(start = .I[1], end = .I[.N]), by = subject_id]
setkey(labs_index, subject_id)

# 创建一个空的数据表来存储结果
preop_labs <- data.table(op_id = character(), 
                        subject_id = character(),
                        item_name = character(), 
                        value = numeric(),
                        chart_time = numeric())

# 遍历operations中的每一行
for (i in 1:nrow(operations)) {
  # 获取当前行的op_id和subject_id
  cur_op_id <- operations$op_id[i]
  cur_subject_id <- operations$subject_id[i]
  
  # 检查subject_id是否为NA
  if (is.na(cur_subject_id)) {
    next  # 如果subject_id为NA，跳过此次循环
  }
  
  # 检查orin_time是否为NA
  if (is.na(operations$orin_time[i])) {
    next  # 如果orin_time为NA，跳过此次循环
  }
  
  # 计算时间阈值：max(admission_time, orin_time - 7*24*60)
  time_threshold <- operations$orin_time[i] - 30*24*60
  
  # 使用索引查找对应subject_id的labs记录
  labs_rows <- labs_index[subject_id == cur_subject_id]
  
  # 检查labs_rows是否包含NA值
  if (nrow(labs_rows) == 0 || any(is.na(labs_rows$start)) || any(is.na(labs_rows$end))) {
    next  # 如果索引包含NA值，跳过此次循环
  }
  
  # 获取该subject_id的所有labs记录
  patient_labs <- labs[labs_rows$start:labs_rows$end]
  
  # 检查并删除chart_time为NA的记录
  patient_labs <- patient_labs[!is.na(chart_time)]
  
  if (nrow(patient_labs) > 0) {
    # 筛选满足时间条件的labs记录：t > time_threshold 且 t < orin_time
    valid_labs <- patient_labs[chart_time > time_threshold & chart_time < operations$orin_time[i]]
    
    if (nrow(valid_labs) > 0) {
      # 对于每个item_name，选择最后一次测量（时间最接近手术时间的）
      last_tests <- valid_labs[, .SD[which.max(chart_time)], by = item_name]
      
      # 添加op_id
      last_tests[, op_id := cur_op_id]
      
      # 将结果添加到preop_labs
      preop_labs <- rbind(preop_labs, last_tests)
    }
  }
  
  # 每处理1000行输出进度
  if (i %% 1000 == 0) {
    cat("已处理", i, "行，共", nrow(operations), "行\n")
  }
}

# # 调整列的顺序
# setcolorder(preop_labs, c("op_id", "subject_id", "item_name", "value", "chart_time"))

# preop_labs[1:3,]

# 保存结果
# fwrite(preop_labs, file = "/data/MOE_project_data/preop_labs_inspire.csv", row.names = FALSE)
preop_labs <- fread("/data/MOE_project_data/preop_labs_inspire.csv")


vitals <- fread("/home/luojiawei/pengxiran_project_data/inspire-a-publicly-available-research-dataset-for-perioperative-medicine-1.2/vitals.csv")
vitals <- as.data.frame(vitals)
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


# 先获取所有唯一的 subject_id
unique_subjects <- unique(operations$subject_id)
n_subjects <- length(unique_subjects)

# 设置随机种子，保证可复现
set.seed(42)

# 随机打乱并分组
shuffled_subjects <- sample(unique_subjects)
n1 <- floor(n_subjects * 0.7)  # 训练集
n2 <- floor(n_subjects * 0.2)  # 测试集
n3 <- n_subjects - n1 - n2     # 验证集

# Assign dataset labels using data.frame syntax to avoid data.table := error
operations$dataset <- 0
operations$dataset[operations$subject_id %in% shuffled_subjects[1:n1]] <- 1    # train set
operations$dataset[operations$subject_id %in% shuffled_subjects[(n1+1):(n1+n2)]] <- 2  # test set
operations$dataset[operations$subject_id %in% shuffled_subjects[(n1+n2+1):n_subjects]] <- 3  # validation set

# 输出分组结果
cat("数据集分组结果:\n")
cat("训练集:", sum(operations$dataset==1), "例 (", round(sum(operations$dataset==1)/nrow(operations)*100,1), "%)\n")
cat("测试集:", sum(operations$dataset==2), "例 (", round(sum(operations$dataset==2)/nrow(operations)*100,1), "%)\n")
cat("验证集:", sum(operations$dataset==3), "例 (", round(sum(operations$dataset==3)/nrow(operations)*100,1), "%)\n")

# 保存 ds_id 文件
fwrite(operations[,c("op_id","death_30d","have_icu","have_aki","have_ali","postop_lung_complications","postop_cardiac_complications","dataset")], file = "./ds_id_inspire.csv", row.names = FALSE)
operations <- as.data.frame(operations)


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
cat("开始填补训练集...\n")
operations[operations$dataset==1, d_static$itemid] <- custom_impute(operations[operations$dataset==1, d_static$itemid], d_static)

cat("开始填补测试集...\n")
operations[operations$dataset==2, d_static$itemid] <- custom_impute(operations[operations$dataset==2, d_static$itemid], d_static)

cat("开始填补验证集...\n")
operations[operations$dataset==3, d_static$itemid] <- custom_impute(operations[operations$dataset==3, d_static$itemid], d_static)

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

# stat_static <- get_stat_wide(operations,
#                               d_static$itemid,
#                               d_static$value_type,
#                               d_static$cont,
#                               d_static,
#                               sep = "\\|")


# save_stats_to_json(stat_static, "stat_static_inspire.json")
# save_stats_to_json(stat_vit, "stat_vit_inspire.json")
# save_stats_to_json(stat_lab, "stat_lab_inspire.json")

stat_static <- load_stats_from_json("stat_static_inspire.json", d_static)
stat_vit <- load_stats_from_json("stat_vit_inspire.json", d_vit)
stat_lab <- load_stats_from_json("stat_lab_inspire.json", d_lab)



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

operations <- as.data.table(operations)
get_1opid_data <- function(k) {
#   k <- 530
  cur_opid <- as.character(operations$op_id[k])
  cur_sid <- operations$subject_id[k]
  cur_hid <- operations$hadm_id[k]
  
  operationsrow <- operations[which(operations$op_id == cur_opid),]
  
  t_start <- operationsrow$opstart_time
  t_end <- operationsrow$opend_time

  vit_idx <- vitals_index[.(cur_opid), on = "op_id"]
  lab_idx <- labs_index[.(cur_opid), on = "op_id"]
  
  if(nrow(vit_idx) > 0 && !is.na(vit_idx$start_idx) && !is.na(vit_idx$end_idx)) {
    vit_k <- vitals[vit_idx$start_idx:vit_idx$end_idx, 2:5, drop=F]
    # Convert chart_time to relative time (subtract t_start)
    vit_k$chart_time <- vit_k$chart_time - t_start
  } else {
    # warning(sprintf("找不到vitals索引或索引为NA，cur_opid: %s", cur_opid))
    vit_k <- vitals[0, drop=F]
  }

  if(nrow(lab_idx) > 0 && !is.na(lab_idx$start_idx) && !is.na(lab_idx$end_idx)) {
    lab_k <- preop_labs[lab_idx$start_idx:lab_idx$end_idx,]
    # Convert chart_time to relative time (subtract t_start)
    lab_k$chart_time <- lab_k$chart_time - t_start
  } else {
    # warning(sprintf("找不到labs索引或索引为NA，cur_sid: %s", cur_sid))
    lab_k <- preop_labs[0,]
  }

  t_lab <- c(0)
  lab_k1 <- resample_long(lab_k,
                              d_lab$itemid,
                              d_lab$value_type,
                              d_lab$agg_f,
                              t_lab,
                              "chart_time",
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

  
  # Calculate duration (t_end and t_start are already in the same time unit)
  duration <- as.numeric(t_end - t_start)
  if (nrow(vit_k) == 0) {
    t_vit <- c(0, duration)
  } else {
    t_vit <- seq(0, duration, 5)
  }
  vit_k1 <- resample_long(vit_k,
                              d_vit$itemid,
                              d_vit$value_type,
                              d_vit$agg_f,
                              t_vit,
                              "chart_time",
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

  x_s <- operationsrow[,d_static$itemid,with=F] %>% as.data.frame()
  x_s <- to_onehot(x_s, 1:ncol(x_s), NULL, get_type(stat_static), stat_static)
  
  index <- c("death_30d","have_icu","have_aki","have_ali","postop_lung_complications","postop_cardiac_complications","postop_stroke")
  y_static <- operationsrow[, ..index, drop = FALSE]
  y_mask1 <- rbind(apply(y_static, 2, function(x) ifelse(is.na(x), 0, 1)))
  y_mask1 <- y_mask1 %>% convert_to_numeric_df()
  y_static <- rbind(apply(y_static, 2, function(x) ifelse(is.na(x), 0, x)))
  y_static <- y_static %>% convert_to_numeric_df()
  
  return(list(lab_k1, mask_lab, 
              vit_k1, mask_vit, 
              x_s, y_static, y_mask1,
              lab_raw, vit_raw))
}


datas <- get_1opid_data(530)
dim(datas[[3]])


# 下面是 inspire 数据集批量导出主程序
# 该函数用于处理单个手术ID的数据，并将其保存到指定文件夹
process_data <- function(k, root_path) {
    id_k <- operations$op_id[k]
    folder_path <- file.path(root_path, id_k)
    create_dir(folder_path, F)
    
    datas <- get_1opid_data(k)
    
    fwrite(datas[[1]], file = file.path(folder_path, "lab.csv"), row.names = F)
    fwrite(datas[[2]], file = file.path(folder_path, "mask_lab.csv"), row.names = F)
    
    fwrite(datas[[3]], file = file.path(folder_path, "vit.csv"), row.names = F)
    fwrite(datas[[4]], file = file.path(folder_path, "mask_vit.csv"), row.names = F)
    
    fwrite(datas[[5]], file = file.path(folder_path, "x_s.csv"), row.names = F)
    fwrite(datas[[6]], file = file.path(folder_path, "y_static.csv"), row.names = F)
    fwrite(datas[[7]], file = file.path(folder_path, "y_mask1.csv"), row.names = F)
    
    fwrite(datas[[8]], file = file.path(folder_path, "lab_raw.csv"), row.names = F)
    fwrite(datas[[9]], file = file.path(folder_path, "vit_raw.csv"), row.names = F)
}


root_path <- "/data/MOE_project_data/inspire"
create_dir(root_path, T)

chunk_size <- 3000
num_rows <- nrow(operations)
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



# ===========================


labs_index <- data.table(
  op_id = as.character(unique(preop_labs$op_id)),
  start_idx = match(unique(preop_labs$op_id), preop_labs$op_id),
  end_idx = c(match(unique(preop_labs$op_id), preop_labs$op_id)[-1] - 1, nrow(preop_labs))
)
setkey(labs_index, op_id)

operations <- as.data.table(operations)
get_1opid_data <- function(k) {
#   k <- 530
  cur_opid <- as.character(operations$op_id[k])
  cur_sid <- operations$subject_id[k]
  cur_hid <- operations$hadm_id[k]
  
  operationsrow <- operations[which(operations$op_id == cur_opid),]
  
  t_start <- operationsrow$opstart_time
  t_end <- operationsrow$opend_time

  vit_idx <- vitals_index[.(cur_opid), on = "op_id"]
  lab_idx <- labs_index[.(cur_opid), on = "op_id"]
  
  if(nrow(vit_idx) > 0 && !is.na(vit_idx$start_idx) && !is.na(vit_idx$end_idx)) {
    vit_k <- vitals[vit_idx$start_idx:vit_idx$end_idx, 2:5, drop=F]
    # Convert chart_time to relative time (subtract t_start)
    vit_k$chart_time <- vit_k$chart_time - t_start
  } else {
    # warning(sprintf("找不到vitals索引或索引为NA，cur_opid: %s", cur_opid))
    vit_k <- vitals[0, drop=F]
  }

  if(nrow(lab_idx) > 0 && !is.na(lab_idx$start_idx) && !is.na(lab_idx$end_idx)) {
    lab_k <- preop_labs[lab_idx$start_idx:lab_idx$end_idx,]
    # Convert chart_time to relative time (subtract t_start)
    lab_k$chart_time <- lab_k$chart_time - t_start
  } else {
    # warning(sprintf("找不到labs索引或索引为NA，cur_sid: %s", cur_sid))
    lab_k <- preop_labs[0,]
  }

  t_lab <- c(0)
  lab_k1 <- resample_long(lab_k,
                              d_lab$itemid,
                              d_lab$value_type,
                              d_lab$agg_f,
                              t_lab,
                              "chart_time",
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

  
  # Calculate duration (t_end and t_start are already in the same time unit)
  duration <- as.numeric(t_end - t_start)
  if (nrow(vit_k) == 0) {
    t_vit <- c(0, duration)
  } else {
    t_vit <- seq(0, duration, 5)
  }
  vit_k1 <- resample_long(vit_k,
                              d_vit$itemid,
                              d_vit$value_type,
                              d_vit$agg_f,
                              t_vit,
                              "chart_time",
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

  x_s <- operationsrow[,d_static$itemid,with=F] %>% as.data.frame()
  x_s <- to_onehot(x_s, 1:ncol(x_s), NULL, get_type(stat_static), stat_static)
  
  index <- c("death_30d","have_icu","have_aki","have_ali","postop_lung_complications","postop_cardiac_complications","postop_stroke")
  y_static <- operationsrow[, ..index, drop = FALSE]
  y_mask1 <- rbind(apply(y_static, 2, function(x) ifelse(is.na(x), 0, 1)))
  y_mask1 <- y_mask1 %>% convert_to_numeric_df()
  y_static <- rbind(apply(y_static, 2, function(x) ifelse(is.na(x), 0, x)))
  y_static <- y_static %>% convert_to_numeric_df()
  
  return(list(lab_k1, mask_lab, 
              vit_k1, mask_vit, 
              x_s, y_static, y_mask1,
              lab_raw, vit_raw))
}


datas <- get_1opid_data(530)
dim(datas[[3]])


# 下面是 inspire 数据集批量导出主程序
# 该函数用于处理单个手术ID的数据，并将其保存到指定文件夹
process_data <- function(k, root_path) {
    id_k <- operations$op_id[k]
    folder_path <- file.path(root_path, id_k)
    create_dir(folder_path, F)
    
    datas <- get_1opid_data(k)
    
    fwrite(datas[[1]], file = file.path(folder_path, "lab.csv"), row.names = F)
    fwrite(datas[[2]], file = file.path(folder_path, "mask_lab.csv"), row.names = F)
    
    fwrite(datas[[3]], file = file.path(folder_path, "vit.csv"), row.names = F)
    fwrite(datas[[4]], file = file.path(folder_path, "mask_vit.csv"), row.names = F)
    
    fwrite(datas[[5]], file = file.path(folder_path, "x_s.csv"), row.names = F)
    fwrite(datas[[6]], file = file.path(folder_path, "y_static.csv"), row.names = F)
    fwrite(datas[[7]], file = file.path(folder_path, "y_mask1.csv"), row.names = F)
    
    fwrite(datas[[8]], file = file.path(folder_path, "lab_raw.csv"), row.names = F)
    fwrite(datas[[9]], file = file.path(folder_path, "vit_raw.csv"), row.names = F)
}


root_path <- "/data/MOE_project_data/inspire"
create_dir(root_path, T)

chunk_size <- 3000
num_rows <- nrow(operations)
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
