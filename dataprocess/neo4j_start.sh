docker run -d --name neo4j \
  --restart always \
  -p 7474:7474 -p 7687:7687 \
  -v /path/to/data:/data \
  -v /path/to/logs:/logs \
  -v /mnt/nfs/kevin:/mnt/nfs/kevin\
  --env 'NEO4J_AUTH=neo4j/peaceandlove' \
  neo4j:2025.11.2