// Azure Container Apps on the Consumption plan: one replica at most, zero when idle, no Log Analytics.
// Within the monthly free grant (180,000 vCPU-seconds and 360,000 GiB-seconds per subscription),
// this costs nothing: about 12.5 hours of active time a month at 4 vCPU and 8 GiB.
//
//   az deployment group create -g <resource group> -f deploy/main.bicep -p image=ghcr.io/<owner>/rag-docs-assistant:latest

@description('Name prefix for the resources.')
param name string = 'rag-docs-assistant'

@description('Region of the resources.')
param location string = resourceGroup().location

@description('Public container image built from deploy/Dockerfile.')
param image string

@description('vCPUs for the replica; memory is twice this in GiB. The Consumption plan allows up to 4.')
@allowed([2, 4])
param cpu int = 4

resource environment 'Microsoft.App/managedEnvironments@2025-07-01' = {
  name: '${name}-env'
  location: location
  properties: {
    // No appLogsConfiguration: logs are not stored, so there is no Log Analytics workspace to pay for.
    // (The API rejects the string 'none' as a destination; leaving the setting out is what means none.)
    workloadProfiles: [
      {
        name: 'Consumption'
        workloadProfileType: 'Consumption'
      }
    ]
  }
}

resource app 'Microsoft.App/containerApps@2025-07-01' = {
  name: name
  location: location
  properties: {
    environmentId: environment.id
    workloadProfileName: 'Consumption'
    configuration: {
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false
      }
    }
    template: {
      containers: [
        {
          name: 'app'
          image: image
          resources: {
            cpu: json(string(cpu))
            memory: '${cpu * 2}Gi'
          }
          env: [
            { name: 'NUM_THREAD', value: string(cpu) }
            { name: 'MAX_CONCURRENT_ANSWERS', value: '1' }
          ]
          probes: [
            {
              // Ollama, the index check and uvicorn need some seconds after the image is pulled.
              type: 'Startup'
              httpGet: { path: '/api/health', port: 8000 }
              initialDelaySeconds: 5
              periodSeconds: 5
              failureThreshold: 60
            }
          ]
        }
      ]
      scale: {
        minReplicas: 0 // nothing runs, and nothing is billed, while nobody uses the demo
        maxReplicas: 1 // caps the cost of heavy traffic: extra requests get 429 instead of new replicas
        rules: [
          {
            name: 'http'
            http: { metadata: { concurrentRequests: '10' } }
          }
        ]
      }
    }
  }
}

output url string = 'https://${app.properties.configuration.ingress.fqdn}'
