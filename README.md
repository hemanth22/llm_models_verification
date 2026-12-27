## Command to verify model

```bash
./model_check.py ibm-granite/granite-4.0-350m                  # checks only
./model_check.py ibm-granite/granite-4.0-350m --smoke          # also generate text
./model_check.py ibm-granite/granite-4.0-350m --context 32768  # memory needed at full context
./model_check.py ibm-granite/granite-4.0-350m --offline        # don't use the network
```

## Command to test the model

```bash
./model_check.py ibm-granite/granite-4.0-1b
python test_model.py ibm-granite/granite-4.0-1b   # downloads the model
```
