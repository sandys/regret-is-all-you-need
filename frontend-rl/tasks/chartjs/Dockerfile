# Chart.js Task Container
# Reproduces visual bug chartjs__Chart.js-8650: rightmost data point gets cut off

FROM node:18-slim

WORKDIR /app

# Install git and python for http server
RUN apt-get update && apt-get install -y git python3 && rm -rf /var/lib/apt/lists/*

# Clone Chart.js and checkout buggy commit
# Need full clone since the commit is old
RUN git clone https://github.com/chartjs/Chart.js.git && \
    cd Chart.js && \
    git checkout 420aa027b305c91380d96d05e39db2767ec1333a

# Install dependencies and build
WORKDIR /app/Chart.js
RUN npm install && npm run build

# Copy test page
WORKDIR /app
COPY test.html /app/test.html
COPY test_fixed.html /app/test_fixed.html

EXPOSE 8080

# Serve the test pages
CMD ["python3", "-m", "http.server", "8080"]
