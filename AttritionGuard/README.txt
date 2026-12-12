AttritionGuard - HRMS620 prototype

Files (keep them all in one folder):
  app.py                           the app
  synthetic_attrition_indian_it.csv  training history (2,000 synthetic employees, from Notebook 1)
  current_employees.csv            demo workforce to score (400 new synthetic employees, no labels)
  data_dictionary.csv              column meanings
  requirements.txt                 libraries, for Streamlit Community Cloud

Run on a Mac:
  1. Unzip, open Terminal, type:  cd  (with a space), drag the folder into Terminal, press Enter
  2. pip3 install -r requirements.txt
  3. streamlit run app.py      (or: python3 -m streamlit run app.py)
  4. Stop with Control + C
