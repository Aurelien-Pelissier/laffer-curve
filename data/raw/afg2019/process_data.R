library(tidyverse)
library(readxl)

setwd("C:/Users/iberlin/Desktop/Fiscal Consolidation") # replace with your own file path


# read in data and select variables
alesina <- read_excel("data/NewComponents1978-2014_final.xlsx", sheet = 3) |>
  janitor::clean_names() |>
  select(country, year, imf_tb, imf_eb, imf_db, imf_ib, imf_cb, imf_trb, 
         dis, receipts)

# generate plan indicator variable and format numbers
alesina <- alesina |>
  mutate(plan = if_else(imf_eb == 1 | imf_tb == 1, 1, 0),
         dis = as.numeric(dis),
         receipts = as.numeric(receipts))

# identify t0 and t3 years for all consolidations
alesina <- alesina |>
  mutate(t_0 = if_else(lead(plan)==1 & lead(year) !=1978, 1, 0),
         t_3 = if_else(lag(plan, 2) == 1 & !(lag(year,2) %in% c(2013, 2014)), 1, 0))


# read in US data for average spending and revenues
us_data <- read.csv("data/us-2014-2023.csv") |>
  janitor::clean_names() |>
  select(time_period, obs_value, measure) |>
  filter(time_period != 2014) |>
  mutate(phase = if_else(time_period %in% (2015:2019), 1, 2))

us_table <- us_data |>
  group_by(measure, phase) |>
  summarize(average = mean(obs_value)) |>
  filter(measure == "YPGTQ" | measure == "YRGTQ") |>
  mutate(measure = case_when(measure == "YPGTQ" ~ "dis",
                             measure == "YRGTQ" ~ "receipts")) |>
  pivot_wider(
    names_from = measure,
    values_from = average
  ) |>
  mutate(year = if_else(phase == 1, 2019, 2023),
         country = "USA",
         US_CONSOL = 1) |>
  select(-phase) 

# add US averages to main data set

alesina_cleaned <- bind_rows(alesina, us_table)
