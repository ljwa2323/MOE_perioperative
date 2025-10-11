

# Load necessary libraries for data manipulation and analysis
packages <- c("data.table", "magrittr")

for (pkg in packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}


root_path <- "/data/MOE_project_data/huaxi/"
folders <- list.files(root_path)
op_id <- folders[1]
list.files(file.path(root_path, op_id))
vit <- fread(file.path(root_path, op_id, "vit.csv"), header = T)
names(vit)

x_s <- fread(file.path(root_path, op_id, "x_s.csv"), header = T)
names(x_s)

read_data <- function(k) {
  # k <- 1
  op_id <- folders[k]
  res <- list()
  res[[1]] <- fread(file.path(root_path, op_id, "lab.csv"), header = T)
  res[[2]] <- fread(file.path(root_path, op_id, "vit.csv"), header = T)
  res[[3]] <- fread(file.path(root_path, op_id, "x_s.csv"), header = T)
  
  if(k %% 1000 == 0) print(k)
  return(res)
}

res_list <- lapply(1:length(folders), read_data)# length(folders)
# res_list[[1]]

# res_list[[91102]] <- read_data(91102)
lab <- do.call(rbind, lapply(res_list, function(x) x[[1]])) %>% as.data.frame
vit <- do.call(rbind, lapply(res_list, function(x) x[[2]]))  %>% as.data.frame
x_s <- do.call(rbind, lapply(res_list, function(x) x[[3]]))  %>% as.data.frame

lab_means <- apply(lab[,2:ncol(lab),drop=F], 2, mean)
lab_sds <- apply(lab[,2:ncol(lab),drop=F], 2, sd)
lab_mins <- apply(lab[,2:ncol(lab),drop=F], 2, min)
lab_sds[lab_sds < 1e-6] <- 1e-6
lab_stdmins <- (lab_mins - lab_means) / lab_sds

vit_means <- apply(vit[,-1,drop=F], 2, mean)
vit_sds <- apply(vit[,-1,drop=F], 2, sd)
vit_mins <- apply(vit[,-1,drop=F], 2, min)
vit_sds[vit_sds < 1e-6] <- 1e-6
vit_stdmins <- (vit_mins - vit_means) / vit_sds

x_s_means <- apply(x_s, 2, mean)
x_s_sds <- apply(x_s, 2, sd)
x_s_mins <- apply(x_s, 2, min)
x_s_sds[x_s_sds < 1e-6] <- 1e-6
tar_vars <- names(x_s_means)[c(2,3,6:11,14:43)]
x_s_means[names(x_s_means) %in% tar_vars] <- 0
x_s_sds[names(x_s_sds)  %in% tar_vars] <- 1
x_s_stdmins <- (x_s_mins - x_s_means) / x_s_sds


lab_df <- data.frame(name = names(lab_means), mean = lab_means, sd = lab_sds, min = lab_mins)
write.csv(lab_df, "/home/luojiawei/MOE_project/param_folder_huaxi/z_param_lab.csv", row.names = FALSE)

vit_df <- data.frame(name = names(vit_means), mean = vit_means, sd = vit_sds, min = vit_mins)
write.csv(vit_df, "/home/luojiawei/MOE_project/param_folder_huaxi/z_param_vit.csv", row.names = FALSE)

x_s_df <- data.frame(name = names(x_s_means), mean = x_s_means, sd = x_s_sds, min = x_s_mins)
write.csv(x_s_df, "/home/luojiawei/MOE_project/param_folder_huaxi/z_param_x_s.csv", row.names = FALSE)
