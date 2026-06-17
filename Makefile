
# Save as: my_project/Makefile
# Run targets with: make <target>  e.g. make install

.PHONY: install test notebook clean

install:
	pip install -r requirements.txt

test:
	pytest tests/

notebook:
	jupyter lab

freeze:
	pip freeze > requirements.txt

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -name "*.pyc" -delete
	find . -name ".ipynb_checkpoints" -exec rm -rf {} +
