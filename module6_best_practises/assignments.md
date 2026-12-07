
## Q1 Refactoring  solution ->refactored batch.py, so it can accept year month format
![output](images/6_q1.png)

## Q2 Installing pytest -> solution installed with pipenv pytest
![output](images/6_q2_1.png)
### verified pytest is installed successfully
![output](images/6_q2_2.png)

## Q3 Writing first unit test - How many rows should be there in the expected dataframe? 
### solution 2 rows as shown in the screenshot used -s to display print statements
![output](images/6_q3.png)

## Q4 Mocking S3 with Localstack
### In both cases we should adjust commands for localstack. What option do we need to use for such purposes? ->  --endpoint-url

### Installed AWS cli
![output](images/q4_aws_install.png)
### Run docker-compose with local stack and aws s3 bucket
![output](images/q4_docker_compose_start_lockstack_s3.png)
### We used `--endpoint-url` and some dummy variables as a access id, key and region
![output](images/q4_s3_created.png)

## Q5 Creating test data 
### What's the size of the file? -> 3269 bytes close to 3620 bytes
![output](images/q5_3620_closest_byte.png)

## Q6 Finish the integration test
###  What's the sum of predicted durations for the test dataframe?
### 36.2777 close to 36.28
![output](images/q6_36_sum_prediction.png)