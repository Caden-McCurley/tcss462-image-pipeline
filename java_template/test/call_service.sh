#!/bin/bash
json='{"name":"Susan Smith","param1":1,"param2":2,"param3":3}'

echo "Invoking Lambda function using API Gateway"
time output=$(curl -s -H "Content-Type: application/json" -X POST -d "$json" https://mqfwqdehub.execute-api.us-east-2.amazonaws.com/test-deploy)
echo ""
echo "JSON RESULT:"
echo "$output" | jq
echo ""

echo "Invoking Lambda function using AWS CLI"
time output=$(aws lambda invoke --invocation-type RequestResponse --cli-binary-format raw-in-base64-out --function-name hello --region us-east-2 --payload "$json" /dev/stdout | head -n 1 | head -c -2; echo)
echo ""
echo "JSON RESULT:"
echo "$output" | jq
echo ""
