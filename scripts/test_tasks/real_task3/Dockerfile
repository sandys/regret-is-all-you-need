# Task 3: JavaScript sorting bug
# Bug: sortByPrice() sorts high→low instead of low→high

FROM node:18-alpine

WORKDIR /app

# Copy package.json and install
COPY package.json .
RUN npm install

# Copy HTML template
COPY index.html .

# Copy BUGGY JavaScript source
COPY src/buggy/app.js .

EXPOSE 3000
CMD ["npm", "run", "dev"]
