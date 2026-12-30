
  #############################################
  #
  #      create synthetic data- Original Code
  #
  ###########################################
  
  # Clear workspace
  rm(list = ls())
  set.seed(123)
  
  # Load packages
  library(rio)
  library(dplyr)
  
  # Load data
  #data_Total <- rio::import("C:/Users/USER/OneDrive - Linköpings universitet/StudentDropoutModelling/totaldropoutset1.csv")
  data_Total<-rio::import("C:/Users/USER/OneDrive - Linköpings universitet/Frank Miller's files - StudentDropoutModelling/totaldropoutset1.csv")
  # Combine two datasets
  combined_data <- rbind(
    data_Total[data_Total$id_database == "TZ12", ],
    data_Total[data_Total$id_database == "TZ13", ]
  )
  
  # Prepare variables
  model_data <- combined_data %>%
    mutate(
      Y_ij = dropout,
      W1_j = asset_elec,
      W2_j = asset_motorbike,
      X1_ij = age,
      X2_ij = factor(gender),
      Z1_ij = english1_imputed,
      Z2_ij = wentToPreschool,
      householdID = id_hh
    ) %>%
    filter(!is.na(Y_ij), !is.na(householdID))
  
  model_data_final <- model_data
  
  
  # illustrate distribution of (number of children in households)
  household <- model_data_final[order(model_data_final[,"householdID"]), "householdID"]
  hh_counts <- table(household)
  table(hh_counts)
  
  hist(hh_counts, breaks=1:16-0.5, main="Histogram of number of household-members", xlab="Number of children")
  
  #==============================#
  # Generate simulated dataset   #
  #==============================#
  
  # Use empirical vector of household IDs
  household <- model_data_final[order(model_data_final[,"householdID"]), "householdID"]
  n <- length(household)
  set.seed(123)
  
  #  
  age         <- round(runif(n, min=6.5, max=16.5))
  gender0     <- rbinom(n, size=1, prob=0.5)
  gender      <- c("Male", "Female")[gender0 + 1]
  hh          <- -5.55+0.375*age
  english     <- rbinom(n, size=1, prob=exp(hh)/(1+exp(hh)))
  preschool   <- rbinom(n, size=1, prob=0.5)
  # random value per household
  hh_unique   <- unique(household)
  ua          <- runif(length(hh_unique))
  ub0         <- rnorm(length(hh_unique))
  ub1         <- rnorm(length(hh_unique))
  asset_h     <- ua[ match(household, hh_unique) ]
  b0          <- ub0[ match(household, hh_unique) ]
  b1          <- ub1[ match(household, hh_unique) ]
  # 20% probability for having electricity, 10% probability for having a motorbike, 5% prob. of having both
  asset_elect <- (asset_h < 0.2)*1.0
  asset_motor <- (asset_h > 0.15 & asset_h < 0.25)*1.0
  
  # generative model, parameters influenced from GLMM analysis with aim of ending up with around 6-7% dropouts
  hg <- -3.6 - 0.6*asset_elect - 0.2*asset_motor - 1.0*english - 0.6*preschool - 0.2*gender0 + 0.45*pmax(age-10, 0) + b0 + b1*english
  dropout <- rbinom(n, size=1, prob=exp(hg)/(1+exp(hg)))
  random_dataset <- data.frame(householdID=household, X1_ij=age, X2_ij=gender, Z1_ij=english, Z2_ij=preschool, W1_j=asset_elect, W2_j=asset_motor, Y_ij=dropout)
  random_dataset
  # check dropout-rate for different ages
  mean(dropout)
  dvsa <- Vectorize(function(a){ mean(dropout[age==a]) })
  round(dvsa(7:16), 3)
  
  