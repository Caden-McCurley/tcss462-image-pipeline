#!/bin/bash

ENCODE_URL="https://cwrtenfrch.execute-api.us-east-2.amazonaws.com/test-deploy"
DECODE_URL="https://gbffljs2v1.execute-api.us-east-2.amazonaws.com/test-deploy"

MSG="ServerlessComputingWithFaas"
SHIFT=22

encode_payload=$(jq -n --arg msg "$MSG" --argjson shift "$SHIFT" '{msg: $msg, shift: $shift}')

echo "Invoking encode Lambda function via API Gateway..."
encode_response=$(curl -s -H "Content-Type: application/json" -X POST -d "$encode_payload" "$ENCODE_URL")
echo "$encode_response" | jq
echo ""

encoded_msg=$(echo "$encode_response" | jq -r '.msg')
decode_payload=$(jq -n --arg msg "$encoded_msg" --argjson shift "$SHIFT" '{msg: $msg, shift: $shift}')

echo "Invoking decode Lambda function via API Gateway..."
decode_response=$(curl -s -H "Content-Type: application/json" -X POST -d "$decode_payload" "$DECODE_URL")
echo "$decode_response" | jq
echo ""
