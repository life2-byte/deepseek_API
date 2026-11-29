# DeepSeek Local Gateway

Experimental starter for a browserless DeepSeek web-account client behind an OpenAI-compatible local API.

This is only the project skeleton. It does not contain an API key, cookie, token, CAPTCHA bypass, or anti-abuse bypass.

## Run

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python server.py

In another terminal:

source venv/bin/activate
python cli.py "hello"

The DeepSeek adapter is intentionally not implemented yet. We will add the legitimate web-session protocol step by step.
