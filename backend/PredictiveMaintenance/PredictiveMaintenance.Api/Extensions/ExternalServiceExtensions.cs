
using System;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Http.Resilience;

namespace PredictiveMaintenance.Api.Extensions;

/// <summary>
/// Provides extension methods for registering external services.
/// </summary>
public static class ExternalServiceExtensions
{
    /// <summary>
    /// Registers all external services used by the application.
    /// </summary>
    /// <param name="services">The dependency injection service collection.</param>
    /// <returns>The service collection for method chaining.</returns>
    public static IServiceCollection AddExternalServices(
        this IServiceCollection services)
    {
        // Registers the HTTP client used to communicate with the ML service.
        services.AddMlService();

        // Register additional external services here.
        // services.AddAnotherService();

        return services;
    }

    /// <summary>
    /// Registers and configures the HTTP client used to communicate with the ML service.
    /// </summary>
    /// <param name="services">The dependency injection service collection.</param>
    /// <returns>The service collection for method chaining.</returns>
    private static IServiceCollection AddMlService(
        this IServiceCollection services)
    {
        services
            // Registers a named HTTP client so the HTTP service factory
            // can retrieve the client associated with the ML service.
            .AddHttpClient("MlService", client =>
            {
                // Sets the base address used for all relative ML service endpoints.
                client.BaseAddress = new Uri("http://localhost:8000");

                // Disables the built-in HttpClient timeout because request timeouts
                // are managed centrally by the resilience pipeline.
                client.Timeout = Timeout.InfiniteTimeSpan;
            })

            // Adds a standard resilience pipeline to protect communication
            // with the ML service against transient failures and timeouts.
            .AddStandardResilienceHandler(options =>
            {
                // Defines the maximum number of additional attempts
                // when a request fails due to a retryable condition.
                options.Retry.MaxRetryAttempts = 3;

                // Defines the initial delay between retry attempts.
                // The standard retry strategy applies exponential backoff and jitter.
                options.Retry.Delay = TimeSpan.FromMilliseconds(1000);

                // Prevents automatic retries for HTTP methods that may cause
                // duplicate operations when the original request was processed
                // but its response was not received.
                options.Retry.DisableForUnsafeHttpMethods();

                // Defines the maximum duration of the entire HTTP operation,
                // including the initial attempt and all retry attempts.
                options.TotalRequestTimeout.Timeout = TimeSpan.FromSeconds(30);

                // Defines the maximum duration allowed for a single HTTP attempt.
                options.AttemptTimeout.Timeout = TimeSpan.FromSeconds(10);

                // Defines the minimum failure ratio required to open
                // the circuit breaker.
                // A value of 0.5 represents a failure ratio of 50%.
                options.CircuitBreaker.FailureRatio = 0.5;

                // Defines the minimum number of operations required
                // within the sampling window before the circuit breaker
                // can evaluate the failure ratio.
                options.CircuitBreaker.MinimumThroughput = 10;

                // Defines the time window used to calculate the failure ratio.
                options.CircuitBreaker.SamplingDuration = TimeSpan.FromSeconds(30);

                // Defines how long the circuit breaker remains open
                // before allowing test requests in the half-open state.
                options.CircuitBreaker.BreakDuration =  TimeSpan.FromSeconds(15);
            });

        return services;
    }
}
