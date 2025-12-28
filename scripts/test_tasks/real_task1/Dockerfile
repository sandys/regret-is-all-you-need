# Real task container with native dev server
# Simulates a SWE-bench task: CSS color bug

FROM node:18-alpine

WORKDIR /app

RUN echo '{"name":"task1","scripts":{"dev":"npx serve -l 3000 -s ."}}' > package.json
RUN npm install serve

# Copy the buggy HTML
COPY buggy.html index.html

EXPOSE 3000
CMD ["npm", "run", "dev"]
