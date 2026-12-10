# Tested on unseen data

The cases in this folder come from the **test part of our dataset** (12 to 26 February 2018), kept apart from training.
**Neither the detector nor the AI agent had seen these anomalies before**, and neither was given the right answers.

- The **detector** was trained on other weeks of the year.
- The **AI agent** investigated each alarm live, with no access to the labels.

These 8 real runs are loaded the first time the platform starts, so its history is not empty. The platform then streams
the same unseen test period live, and the agent investigates new alarms as they come.
