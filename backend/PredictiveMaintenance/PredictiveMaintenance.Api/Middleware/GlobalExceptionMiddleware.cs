using System;
using System.Collections.Generic;
using System.Text;
using System.ComponentModel.DataAnnotations;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging;
using PredictiveMaintenance.Core.Exceptions;



namespace PredictiveMaintenance.Api.Middleware;
/// <summary>
/// Middleware responsible for handling unhandled application exceptions.
/// </summary>
public sealed class GlobalExceptionMiddleware
{
    private readonly RequestDelegate _next;
    private readonly ILogger<GlobalExceptionMiddleware> _logger;

    /// <summary>
    /// Initializes a new instance of the <see cref="GlobalExceptionMiddleware"/> class.
    /// </summary>
    public GlobalExceptionMiddleware(RequestDelegate next, ILogger<GlobalExceptionMiddleware> logger)
    {
        _next = next;
        _logger = logger;
    }

    /// <summary>
    /// Executes the next middleware and handles any unhandled exception.
    /// </summary>
    public async Task InvokeAsync(HttpContext context)
    {
        try
        {
            await _next(context);
        }
        catch (Exception exception)
        {
            if (context.RequestAborted.IsCancellationRequested)
            {
                _logger.LogDebug("The request was cancelled by the client. TraceId: {TraceId}", context.TraceIdentifier);
                return;
            }

            if (context.Response.HasStarted)
            {
                _logger.LogError(exception, "An exception occurred after the HTTP response had started. TraceId: {TraceId}", context.TraceIdentifier);
                throw;
            }

            var (statusCode, title, detail) = MapException(exception);

            if (statusCode >= StatusCodes.Status500InternalServerError)
            {
                _logger.LogError(exception, "An unexpected error occurred. TraceId: {TraceId}", context.TraceIdentifier);
            }
            else
            {
                _logger.LogWarning(exception, "An application error occurred. StatusCode: {StatusCode}, TraceId: {TraceId}", statusCode, context.TraceIdentifier);
            }

            context.Response.Clear();
            context.Response.StatusCode = statusCode;

            var problemDetails = new ProblemDetails
            {
                Status = statusCode,
                Title = title,
                Detail = detail,
                Instance = context.Request.Path
            };

            problemDetails.Extensions["traceId"] = context.TraceIdentifier;

            await context.Response.WriteAsJsonAsync(problemDetails);
        }
    }

    private static (int StatusCode, string Title, string Detail) MapException(Exception exception)
    {
        return exception switch
        {
            NotFoundException =>
                (StatusCodes.Status404NotFound, "Resource not found", exception.Message),

            Core.Exceptions.ValidationException =>
                (StatusCodes.Status400BadRequest, "Validation failed", exception.Message),

            ConflictException =>
                (StatusCodes.Status409Conflict, "Resource conflict", exception.Message),

            UnauthorizedException =>
                (StatusCodes.Status401Unauthorized, "Unauthorized", exception.Message),

            ForbiddenException =>
                (StatusCodes.Status403Forbidden, "Forbidden", exception.Message),

            TimeoutException =>
                (StatusCodes.Status504GatewayTimeout, "Gateway timeout",
                    "The operation timed out."),

            HttpRequestException =>
                (StatusCodes.Status503ServiceUnavailable, "Service unavailable",
                    "An external service is currently unavailable."),

            _ =>
                (StatusCodes.Status500InternalServerError, "Internal server error",
                    "An unexpected error occurred.")
        };
    }
}
