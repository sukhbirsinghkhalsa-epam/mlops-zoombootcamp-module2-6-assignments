
## Q1. What is the shape of the downloaded data? How many rows are there?
- Start with baseline_model_nyc_taxi_data.ipynb. Download the March 2024 Green Taxi data. We will use this data to simulate a production usage of a taxi trip duration prediction service.
### - Answer -> 57457

![output](images/5.1.png)


## Q2 What metric did you choose?
- Let's expand the number of data quality metrics we’d like to monitor! Please add one metric of your choice and a quantile value for the "fare_amount" column (quantile=0.5).
### - Answer -> ColumnQuantileMetric with quantile = 0.5 for the fare_amount column.

### CODE
![output](images/5.2.1.png)
### DIAGRAM
![output](images/5.2.2.png)


## Q3. What is the maximum value of metric quantile = 0.5 on the "fare_amount" column during March 2024 (calculated daily)?
- Let’s start monitoring. Run expanded monitoring for a new batch of data (March 2024).
### - Answer -> 14.2
![output](images/5.3.1.png)


## Q4.Where to place a dashboard config file?
- Finally, let’s add panels with new added metrics to the dashboard. After we customize the dashboard let's save a dashboard config, so that we can access it later. Hint: click on “Save dashboard” to access JSON configuration of the dashboard. This configuration should be saved locally.


### - Answer -> module_5_ml_moniotring/dashboards
### DASHBOARD
![output](images/5.4.1.png)
### JSON FILE
![output](images/5.4.2.png)
### FOLDER STRUCTURE
![output](images/5.4.3.png)

