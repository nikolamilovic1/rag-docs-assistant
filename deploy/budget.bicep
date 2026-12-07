// A monthly cost budget for the subscription that emails you when spending starts.
// It only alerts; it does not stop anything.
//
//   az deployment sub create -l italynorth -f deploy/budget.bicep -p contactEmail=you@example.com

targetScope = 'subscription'

@description('Monthly budget in the billing currency.')
param amount int = 1

@description('Who gets the alerts.')
param contactEmail string

@description('First day of the current month; budgets must start on the first of a month.')
param startDate string = '${utcNow('yyyy-MM')}-01'

resource budget 'Microsoft.Consumption/budgets@2024-08-01' = {
  name: 'rag-docs-assistant'
  properties: {
    category: 'Cost'
    amount: amount
    timeGrain: 'Monthly'
    timePeriod: {
      startDate: startDate
    }
    notifications: {
      anySpend: {
        enabled: true
        operator: 'GreaterThan'
        threshold: 1 // percent of the budget, so the first cent or so triggers it
        thresholdType: 'Actual'
        contactEmails: [contactEmail]
      }
      forecastOverBudget: {
        enabled: true
        operator: 'GreaterThan'
        threshold: 100
        thresholdType: 'Forecasted'
        contactEmails: [contactEmail]
      }
    }
  }
}
